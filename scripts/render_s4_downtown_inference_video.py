"""Render an S4 Isaac high-fidelity scene inference video to MP4.

This renderer is intentionally conservative: it uses already captured Isaac
Sim scene views as the visual background, and overlays the real Patch281/S4
telemetry as an inference/safety map. It does not claim rotor-level learned
control or pixel-accurate camera projection.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE_ROOT = ROOT / "isaaclab_high_fidelity_scenes"
DEFAULT_SCENE_DIR = DEFAULT_SCENE_ROOT / "hi_fi_search_rescue_downtown_highrise"
DEFAULT_RUN_DIR = (
    ROOT
    / "datasets"
    / "s4_rescue_50x50x8_2026-06-23"
    / "results"
    / "patch281v15_rep57_timefrac_step005_anchor060_volclamp1_family_runs"
    / "patch281v15_rep57_timefrac_step005_anchor060_volclamp1_safety_aware_qd_z2pair_zpush_s282202_2026-06-23"
)
DEFAULT_TASK_SCORE = (
    ROOT
    / "datasets"
    / "s4_rescue_50x50x8_2026-06-23"
    / "results"
    / "patch281v15_rep57_timefrac_step005_anchor060_volclamp1_safety3_task_scoring_2026-06-24"
    / "patch281u_task_scoring_adapter.json"
)
DEFAULT_OUTPUT = Path.home() / "Desktop" / "SWEVO_QD_Safety_Isaac_S4_downtown_v15_inference.mp4"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("C:/Windows/Fonts/simsun.ttc"),
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


FONT_TITLE = _font(34, True)
FONT_H1 = _font(24, True)
FONT_MID = _font(18)
FONT_SMALL = _font(14)
FONT_TINY = _font(12)


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", default=str(DEFAULT_SCENE_DIR))
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--task-score", default=str(DEFAULT_TASK_SCORE))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--duration-s", type=float, default=18.0)
    parser.add_argument("--trail", type=int, default=96)
    return parser


def _fit_crop(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    target_w, target_h = size
    image = image.convert("RGB")
    scale = max(target_w / image.width, target_h / image.height)
    resized = image.resize((int(image.width * scale + 0.5), int(image.height * scale + 0.5)), Image.Resampling.LANCZOS)
    left = max(0, (resized.width - target_w) // 2)
    top = max(0, (resized.height - target_h) // 2)
    return resized.crop((left, top, left + target_w, top + target_h))


def _scene_images(scene_dir: Path) -> list[tuple[str, Image.Image]]:
    items = [
        ("全景：城市高楼搜救场景", scene_dir / "hi_fi_search_rescue_downtown_highrise_overview.png"),
        ("入口：低空街谷与建筑入口", scene_dir / "hi_fi_search_rescue_downtown_highrise_street_entry_low.png"),
        ("室内：塔楼剖切搜索区域", scene_dir / "hi_fi_search_rescue_downtown_highrise_tower_cutaway_indoor.png"),
    ]
    images: list[tuple[str, Image.Image]] = []
    for label, path in items:
        if path.exists():
            images.append((label, Image.open(path).convert("RGB")))
    if not images:
        raise FileNotFoundError(f"No downtown scene images found under {scene_dir}")
    return images


def _list_scene_manifests(scene_root: Path) -> list[dict[str, Any]]:
    scenes = []
    for manifest_path in sorted(scene_root.glob("hi_fi_search_rescue_*/*_manifest.json")):
        report = _read_json(manifest_path)
        semantics = report.get("mission_semantics", {})
        scenes.append(
            {
                "title": report.get("title"),
                "scene_key": report.get("scene_key"),
                "task_type": semantics.get("task_type"),
                "targets": len(semantics.get("targets", [])),
                "waypoints": len(semantics.get("waypoints", [])),
                "requires_building_entry": bool(semantics.get("requires_building_entry", False)),
                "targets_inside_building": bool(semantics.get("targets_inside_building", False)),
                "usd_path": report.get("usd_path"),
            }
        )
    return scenes


def _load_positions(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    report_path = run_dir / "patch242_live_cf2x_policy_loop_report.json"
    telemetry_path = run_dir / "patch242_live_cf2x_telemetry.json"
    report = _read_json(report_path)
    telemetry = _read_json(telemetry_path)
    policy_records = telemetry.get("policy_records", [])
    if not policy_records:
        raise ValueError(f"No policy_records in {telemetry_path}")
    positions = np.asarray([rec["positions_scene_xyz"] for rec in policy_records], dtype=float)
    if positions.ndim != 3 or positions.shape[2] != 3:
        raise ValueError(f"Expected positions [T,N,3], got {positions.shape}")
    sim_dt = float(report.get("dt", 0.005))
    sim_times = np.asarray([float(rec.get("sim_step", idx)) * sim_dt for idx, rec in enumerate(policy_records)], dtype=float)
    if sim_times.size:
        sim_times = sim_times - float(sim_times[0])
    return report, telemetry, positions, sim_times


def _target_found_history(targets: np.ndarray, positions: np.ndarray, radius: float) -> np.ndarray:
    found = np.zeros(len(targets), dtype=bool)
    history = []
    for frame in positions:
        if len(targets):
            dists = np.linalg.norm(frame[:, None, :] - targets[None, :, :], axis=2)
            found = np.logical_or(found, np.any(dists <= radius, axis=0))
        history.append(found.copy())
    return np.asarray(history, dtype=bool)


def _pairwise_min_xy(frame: np.ndarray) -> float:
    best = float("inf")
    for a, b in itertools.combinations(frame[:, :2], 2):
        best = min(best, float(np.linalg.norm(a - b)))
    return best if math.isfinite(best) else 0.0


def _panel(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: tuple[int, int, int, int], outline: tuple[int, int, int, int] | None = None) -> None:
    draw.rounded_rectangle(box, radius=12, fill=fill, outline=outline, width=1 if outline else 0)


def _text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font, fill=(240, 246, 255), anchor: str | None = None) -> None:
    x, y = xy
    draw.text((x + 1, y + 1), text, font=font, fill=(0, 0, 0, 140), anchor=anchor)
    draw.text((x, y), text, font=font, fill=fill, anchor=anchor)


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for token in text.split(" "):
        candidate = token if not current else f"{current} {token}"
        if draw.textlength(candidate, font=font) <= max_width:
            current = candidate
            continue
        if current:
            lines.append(current)
        current = token
    if current:
        lines.append(current)
    return lines or [text]


def _wrapped_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font,
    *,
    max_width: int,
    fill=(240, 246, 255),
    line_step: int = 22,
) -> int:
    x, y = xy
    for line in _wrap_text(draw, text, font, max_width):
        _text(draw, (x, y), line, font, fill=fill)
        y += line_step
    return y


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _blend_scene(images: list[tuple[str, Image.Image]], frame_idx: int, total_frames: int, size: tuple[int, int]) -> tuple[str, Image.Image]:
    if len(images) == 1:
        return images[0][0], _fit_crop(images[0][1], size)
    phase = frame_idx / max(1, total_frames - 1)
    scaled = phase * len(images)
    idx = min(len(images) - 1, int(scaled))
    local = scaled - idx
    next_idx = min(len(images) - 1, idx + 1)
    label_a, img_a = images[idx]
    label_b, img_b = images[next_idx]
    base_a = _fit_crop(img_a, size)
    if idx == next_idx or local < 0.15:
        label = label_a
        mixed = base_a
    elif local > 0.85:
        label = label_b
        mixed = _fit_crop(img_b, size)
    else:
        alpha = (local - 0.15) / 0.70
        label = f"{label_a} -> {label_b}"
        mixed = Image.blend(base_a, _fit_crop(img_b, size), alpha)
    # Subtle camera drift so the still Isaac captures read like a recorded clip.
    zoom = 1.04 + 0.018 * math.sin(2.0 * math.pi * phase)
    w, h = mixed.size
    zw, zh = int(w / zoom), int(h / zoom)
    cx = w // 2 + int(18 * math.sin(2.0 * math.pi * phase * 0.7))
    cy = h // 2 + int(10 * math.cos(2.0 * math.pi * phase * 0.6))
    left = max(0, min(w - zw, cx - zw // 2))
    top = max(0, min(h - zh, cy - zh // 2))
    drift = mixed.crop((left, top, left + zw, top + zh)).resize((w, h), Image.Resampling.LANCZOS)
    drift = ImageEnhance.Contrast(drift).enhance(1.04)
    return label, drift


def _map_point(x: float, y: float, bounds: tuple[float, float, float, float], box: tuple[int, int, int, int]) -> tuple[int, int]:
    xmin, xmax, ymin, ymax = bounds
    left, top, right, bottom = box
    px = left + (x - xmin) / max(1e-6, xmax - xmin) * (right - left)
    py = bottom - (y - ymin) / max(1e-6, ymax - ymin) * (bottom - top)
    return int(round(px)), int(round(py))


def _draw_map(
    canvas: Image.Image,
    *,
    frame_idx: int,
    positions: np.ndarray,
    targets: np.ndarray,
    waypoints: np.ndarray,
    found_history: np.ndarray,
    report: dict[str, Any],
    task_row: dict[str, Any] | None,
    sim_times: np.ndarray,
    trail: int,
) -> None:
    draw = ImageDraw.Draw(canvas, "RGBA")
    w, h = canvas.size
    panel = (878, 74, w - 28, h - 36)
    _panel(draw, panel, (10, 17, 24, 224), (86, 105, 125, 210))
    _text(draw, (panel[0] + 18, panel[1] + 14), "推理与安全可视化", FONT_H1)
    _text(draw, (panel[0] + 18, panel[1] + 46), "S4 downtown high-rise / 8-agent free-layout", FONT_TINY, fill=(176, 198, 215))

    map_box = (panel[0] + 22, panel[1] + 86, panel[2] - 22, panel[1] + 422)
    draw.rounded_rectangle(map_box, radius=8, fill=(15, 26, 35, 235), outline=(82, 101, 118, 230), width=1)
    xmin, xmax, ymin, ymax = -84.0, 84.0, -72.0, 66.0
    bounds = (xmin, xmax, ymin, ymax)
    for gx in np.linspace(xmin, xmax, 7):
        x0, y0 = _map_point(float(gx), ymin, bounds, map_box)
        x1, y1 = _map_point(float(gx), ymax, bounds, map_box)
        draw.line((x0, y0, x1, y1), fill=(45, 61, 74, 120), width=1)
    for gy in np.linspace(ymin, ymax, 6):
        x0, y0 = _map_point(xmin, float(gy), bounds, map_box)
        x1, y1 = _map_point(xmax, float(gy), bounds, map_box)
        draw.line((x0, y0, x1, y1), fill=(45, 61, 74, 120), width=1)

    if len(waypoints):
        wp_points = [_map_point(float(x), float(y), bounds, map_box) for x, y, _z in waypoints]
        if len(wp_points) > 1:
            draw.line(wp_points, fill=(210, 217, 226, 130), width=2)
        for i, pt in enumerate(wp_points):
            r = 3 if i else 5
            draw.ellipse((pt[0] - r, pt[1] - r, pt[0] + r, pt[1] + r), fill=(198, 207, 218, 180))

    found = found_history[frame_idx] if len(found_history) else np.zeros(len(targets), dtype=bool)
    for i, target in enumerate(targets):
        px, py = _map_point(float(target[0]), float(target[1]), bounds, map_box)
        color = (86, 245, 145, 245) if bool(found[i]) else (70, 164, 103, 190)
        ring = (173, 255, 204, 200) if bool(found[i]) else (118, 189, 143, 130)
        draw.ellipse((px - 9, py - 9, px + 9, py + 9), fill=color, outline=ring, width=2)
        _text(draw, (px + 12, py - 10), f"T{i}", FONT_TINY, fill=(220, 255, 231))

    palette = [
        (64, 150, 255),
        (255, 141, 72),
        (80, 222, 118),
        (245, 86, 91),
        (188, 126, 255),
        (255, 205, 80),
        (89, 224, 220),
        (244, 126, 196),
    ]
    start = max(0, frame_idx - max(1, int(trail)))
    for agent_id in range(positions.shape[1]):
        color = palette[agent_id % len(palette)]
        pts = [_map_point(float(x), float(y), bounds, map_box) for x, y in positions[start : frame_idx + 1, agent_id, :2]]
        if len(pts) > 1:
            draw.line(pts, fill=(*color, 185), width=3)
        px, py = _map_point(float(positions[frame_idx, agent_id, 0]), float(positions[frame_idx, agent_id, 1]), bounds, map_box)
        draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=(*color, 245), outline=(255, 255, 255, 230), width=1)
        if agent_id < 4:
            _text(draw, (px + 8, py - 12), f"U{agent_id}", FONT_TINY, fill=(235, 242, 255))

    frame = positions[frame_idx]
    min_sep = _pairwise_min_xy(frame)
    coverage = float(found.sum() / max(1, len(targets)))
    boundary_inside = float(task_row.get("boundary_inside_ratio", 1.0)) if task_row else 1.0
    quality = float(task_row.get("task_quality_score", 0.0)) if task_row else 0.0
    proximity = float(task_row.get("target_proximity_score", 0.0)) if task_row else 0.0
    elapsed = float(sim_times[frame_idx]) if frame_idx < len(sim_times) else 0.0
    stats_y = map_box[3] + 14
    stats = [
        ("时间", f"{elapsed:05.1f}s"),
        ("目标发现", f"{int(found.sum())}/{len(targets)}  coverage={coverage:.2f}"),
        ("最近安全距离", f"{min_sep:.2f} m"),
        ("边界约束", f"inside={boundary_inside:.2f}"),
        ("任务质量", f"{quality:.3f}  proximity={proximity:.3f}"),
    ]
    for idx, (key, value) in enumerate(stats):
        y = stats_y + idx * 26
        _text(draw, (panel[0] + 24, y), key, FONT_SMALL, fill=(160, 181, 201))
        _text(draw, (panel[0] + 134, y), value, FONT_SMALL, fill=(238, 246, 255))

    _wrapped_text(
        draw,
        (panel[0] + 24, stats_y + len(stats) * 26 + 8),
        "机制：free-layout gene | soft anchor/role | safety filter | repair-aware QD；任务质量只做诊断。",
        FONT_TINY,
        max_width=panel[2] - panel[0] - 48,
        fill=(166, 184, 202),
        line_step=16,
    )


def _draw_header(
    canvas: Image.Image,
    *,
    scene_label: str,
    frame_idx: int,
    total_frames: int,
    report: dict[str, Any],
    task_score: dict[str, Any] | None,
) -> None:
    draw = ImageDraw.Draw(canvas, "RGBA")
    w, _h = canvas.size
    draw.rectangle((0, 0, w, 68), fill=(5, 10, 15, 210))
    _text(draw, (26, 14), "IsaacLab 高保真搜救场景：安全约束下的 Free-layout QD Swarm 推理回放", FONT_TITLE)
    label = report.get("override_gene_label", "safety-aware free-layout gene")
    score = task_score.get("mean_task_quality_score") if task_score else None
    subtitle = f"{scene_label} | {label}"
    if score is not None:
        subtitle += f" | safety3 mean task quality={float(score):.3f}"
    subtitle += f" | frame {frame_idx:03d}/{total_frames - 1:03d}"
    _text(draw, (28, 52), subtitle, FONT_TINY, fill=(190, 207, 224))


def _draw_left_overlay(canvas: Image.Image, *, manifest: dict[str, Any], report: dict[str, Any]) -> None:
    draw = ImageDraw.Draw(canvas, "RGBA")
    box = (26, 548, 838, 688)
    _panel(draw, box, (6, 11, 18, 205), (70, 95, 120, 165))
    semantics = manifest.get("mission_semantics", {})
    lines = [
        "核心流程：QD free-layout gene -> per-agent soft anchors -> safety filter -> executor -> rollout -> realized descriptor -> archive update",
        "当前视频：downtown high-rise，8 架无人机，真实 S4 telemetry，含边界/目标/安全距离诊断。",
        f"约束：building entry={bool(semantics.get('requires_building_entry'))}，targets inside building={bool(semantics.get('targets_inside_building'))}，altitude ceiling={semantics.get('altitude_ceiling_m', 'NA')}m。",
        f"控制声明：{report.get('claim_scope', 'manifest-conditioned high-level validation; not rotor-level RL training')}",
    ]
    y = box[1] + 14
    for line in lines:
        y = _wrapped_text(
            draw,
            (box[0] + 16, y),
            line,
            FONT_SMALL,
            max_width=box[2] - box[0] - 32,
            fill=(232, 241, 250),
            line_step=21,
        )
        y += 5


def render_video(
    *,
    scene_dir: Path,
    run_dir: Path,
    task_score_path: Path,
    output_path: Path,
    width: int,
    height: int,
    fps: int,
    duration_s: float,
    trail: int,
) -> dict[str, Any]:
    manifest = _read_json(scene_dir / "hi_fi_search_rescue_downtown_highrise_manifest.json")
    report, _telemetry, positions, sim_times = _load_positions(run_dir)
    task_score = _read_json(task_score_path) if task_score_path.exists() else None
    task_row = None
    if task_score:
        for row in task_score.get("rows", []):
            if Path(str(row.get("run_dir", ""))).resolve() == run_dir.resolve():
                task_row = row
                break
    semantics = manifest.get("mission_semantics", {})
    targets = np.asarray(semantics.get("targets", []), dtype=float)
    waypoints = np.asarray(semantics.get("waypoints", []), dtype=float)
    found_history = _target_found_history(targets, positions, radius=6.0)
    images = _scene_images(scene_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_frames = max(1, int(round(duration_s * fps)))
    source_indices = np.linspace(0, len(positions) - 1, total_frames).astype(int)
    writer = imageio.get_writer(str(output_path), fps=max(1, fps), codec="libx264", quality=8, macro_block_size=16)
    try:
        for out_idx, source_idx in enumerate(source_indices):
            scene_label, bg = _blend_scene(images, out_idx, total_frames, (width, height))
            # Darken only enough to make the telemetry readable.
            overlay = Image.new("RGBA", bg.size, (0, 0, 0, 42))
            frame = Image.alpha_composite(bg.convert("RGBA"), overlay)
            # Give the left side a little local depth.
            vignette = Image.new("L", (width, height), 0)
            vdraw = ImageDraw.Draw(vignette)
            vdraw.ellipse((-320, -150, 1160, 930), fill=138)
            vignette = vignette.filter(ImageFilter.GaussianBlur(90))
            shade = Image.new("RGBA", (width, height), (0, 0, 0, 92))
            frame = Image.composite(frame, Image.alpha_composite(frame, shade), vignette)
            _draw_header(frame, scene_label=scene_label, frame_idx=source_idx, total_frames=len(positions), report=report, task_score=task_score)
            _draw_left_overlay(frame, manifest=manifest, report=report)
            _draw_map(
                frame,
                frame_idx=int(source_idx),
                positions=positions,
                targets=targets,
                waypoints=waypoints,
                found_history=found_history,
                report=report,
                task_row=task_row,
                sim_times=sim_times,
                trail=int(trail),
            )
            writer.append_data(np.asarray(frame.convert("RGB")))
    finally:
        writer.close()

    summary = {
        "schema": "md_qd_swarm_s4_downtown_inference_video_summary_v1",
        "video_path": str(output_path),
        "scene_manifest": str(scene_dir / "hi_fi_search_rescue_downtown_highrise_manifest.json"),
        "run_dir": str(run_dir),
        "telemetry": str(run_dir / "patch242_live_cf2x_telemetry.json"),
        "scene_key": manifest.get("scene_key"),
        "scene_title": manifest.get("title"),
        "agent_count": int(positions.shape[1]),
        "source_frames": int(positions.shape[0]),
        "rendered_frames": int(total_frames),
        "fps": int(fps),
        "duration_sec": float(total_frames / max(1, fps)),
        "targets": int(len(targets)),
        "waypoints": int(len(waypoints)),
        "task_row": task_row,
        "available_isaac_scenes": _list_scene_manifests(DEFAULT_SCENE_ROOT),
        "claim_boundary": (
            "Video uses Isaac high-fidelity scene captures plus real S4 telemetry overlay; "
            "it is an inference/safety visualization, not a pixel-accurate rotor-level viewport recording."
        ),
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    args = _build_argparser().parse_args()
    summary = render_video(
        scene_dir=Path(args.scene_dir),
        run_dir=Path(args.run_dir),
        task_score_path=Path(args.task_score),
        output_path=Path(args.output),
        width=int(args.width),
        height=int(args.height),
        fps=int(args.fps),
        duration_s=float(args.duration_s),
        trail=int(args.trail),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
