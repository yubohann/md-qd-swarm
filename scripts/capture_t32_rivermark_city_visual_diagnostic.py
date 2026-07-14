"""Capture fixed multi-angle RGB views of the official Rivermark City USD.

This is an explicitly non-task visual diagnostic.  It opens the official City
USD and captures the rendered viewport only: no target generation, UAVs,
policy, episode, physics rollout, label, or C3 artifact is created.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any


DEFAULT_USD = Path(
    r"C:\Users\Administrator\IsaacLab\asset_packages\active_rivermark_city_keep_20260703"
    r"\official_isaacsim_assets_5_1\extracted\Assets\Isaac\5.1\Isaac\Environments\Outdoor\Rivermark\rivermark.usd"
)
DEFAULT_OUTPUT = Path(r"C:\Users\Administrator\Desktop\Rivermark_City_visual_diagnostic_20260714_r3")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", type=Path, default=DEFAULT_USD)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--warmup-frames", type=int, default=90)
    return parser.parse_args()


def _safe_output(path: Path) -> Path:
    resolved = path.resolve()
    if resolved.drive.upper() == "F:":
        raise ValueError("F: is read-only and cannot be used for diagnostic output.")
    return resolved


def _wait_for_stage(simulation_app: Any, timeout_s: float = 180.0) -> Any:
    import omni.usd

    context = omni.usd.get_context()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        simulation_app.update()
        stage = context.get_stage()
        loading = context.get_stage_loading_status()
        pending = int(loading[2]) if len(loading) >= 3 else 0
        if pending == 0 and stage is not None and stage.GetPseudoRoot().IsValid():
            # Give Hydra a small fixed settling interval after USD resolution.
            for _ in range(20):
                simulation_app.update()
            return stage
    raise TimeoutError(f"USD stage did not become available within {timeout_s:.0f}s")


def _views() -> list[dict[str, tuple[float, float, float]]]:
    # Fixed visual framing around the official Rivermark City's documented
    # central 92 x 92 m block.  This intentionally does not inspect or load
    # any target manifest, hidden state, or C3 task content.  We avoid a full
    # USD BBoxCache traversal: unresolved leaf assets make its aggregate bound
    # invalid in precisely the incomplete package being diagnosed.
    return [
        {
            "name": "01_overview_southwest",
            "eye": (60.0, -78.0, 42.0),
            "target": (0.0, -2.0, 8.0),
        },
        {
            "name": "02_overview_northeast",
            "eye": (-72.0, -70.0, 48.0),
            "target": (0.0, -2.0, 8.0),
        },
        {
            "name": "03_overview_northwest",
            "eye": (78.0, 60.0, 46.0),
            "target": (0.0, -2.0, 8.0),
        },
        {
            "name": "04_low_south_to_center",
            "eye": (-70.0, 68.0, 42.0),
            "target": (0.0, -2.0, 8.0),
        },
        {
            "name": "05_low_west_to_center",
            "eye": (0.0, -70.0, 16.0),
            "target": (0.0, -2.0, 9.0),
        },
    ]


def _capture_viewport(
    simulation_app: Any,
    png_path: Path,
    width: int,
    height: int,
    warmup_frames: int,
) -> dict[str, Any]:
    import carb
    import omni.renderer_capture
    from PIL import Image, ImageStat

    settings = carb.settings.get_settings()
    settings.set("/app/renderer/resolution/width", width)
    settings.set("/app/renderer/resolution/height", height)
    try:
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
        if viewport is not None:
            viewport.set_texture_resolution((width, height))
    except Exception as error:  # capture still has a swapchain fallback
        print(f"warning: could not set viewport resolution: {error}", file=sys.stderr, flush=True)

    for _ in range(max(1, warmup_frames)):
        simulation_app.update()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    if png_path.exists():
        raise FileExistsError(f"Refusing to overwrite a screenshot: {png_path}")
    renderer = omni.renderer_capture.acquire_renderer_capture_interface()
    renderer.capture_next_frame_swapchain(str(png_path))
    deadline = time.monotonic() + 45.0
    while time.monotonic() < deadline:
        simulation_app.update()
        if png_path.is_file() and png_path.stat().st_size > 10_000:
            break
    if not (png_path.is_file() and png_path.stat().st_size > 10_000):
        raise RuntimeError(f"Renderer capture did not create a valid PNG: {png_path}")
    image = Image.open(png_path).convert("RGB")
    statistic = ImageStat.Stat(image.convert("L"))
    return {
        "path": str(png_path),
        "sha256": _sha256(png_path),
        "width": int(image.width),
        "height": int(image.height),
        "size_bytes": int(png_path.stat().st_size),
        "mean_luma": float(statistic.mean[0]),
        "std_luma": float(statistic.stddev[0]),
        "nonblank": bool(statistic.stddev[0] > 2.0 and png_path.stat().st_size > 10_000),
        "capture_method": "renderer_swapchain_rgb",
    }


def main() -> int:
    args = _parse_args()
    usd = args.usd.resolve()
    output_dir = _safe_output(args.output_dir)
    if not usd.is_file():
        raise FileNotFoundError(f"Official Rivermark City USD was not found: {usd}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to reuse diagnostic output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)

    # Import after argument validation, before importing any Omniverse module.
    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": True})
    report: dict[str, Any] = {
        "schema": "t32_rivermark_city_visual_diagnostic_v1",
        "diagnostic_only": True,
        "not_a_rollout": True,
        "not_c3_data": True,
        "not_training": True,
        "not_validation_or_blind": True,
        "scene_completeness_known_failed": True,
        "claim_boundary": (
            "Rendered visual inspection of the current incomplete official City package only. "
            "It cannot establish collision completeness, C3/RL/QD performance, or any experimental result."
        ),
        "usd": {"path": str(usd), "sha256": _sha256(usd)},
        "output_dir": str(output_dir),
        "requested_resolution": {"width": args.width, "height": args.height},
        "views": [],
    }
    try:
        import omni.usd
        from isaacsim.core.utils.viewports import set_camera_view

        context = omni.usd.get_context()
        if not context.open_stage(str(usd)):
            raise RuntimeError(f"Omniverse context refused City USD: {usd}")
        stage = _wait_for_stage(simulation_app)
        report["camera_framing_region_m"] = {
            "center": [0.0, -2.0, 8.0],
            "extent_xy": [92.0, 92.0],
            "source": "fixed visual framing; no BBoxCache traversal or task manifest used",
        }
        for view in _views():
            name = str(view["name"])
            eye = view["eye"]
            target = view["target"]
            print(f"[capture] {name}: eye={eye}; target={target}", flush=True)
            set_camera_view(eye=eye, target=target, camera_prim_path="/OmniverseKit_Persp")
            capture = _capture_viewport(
                simulation_app,
                output_dir / f"{name}.png",
                int(args.width),
                int(args.height),
                int(args.warmup_frames),
            )
            report["views"].append({"name": name, "eye": eye, "target": target, **capture})
            print(f"[captured] {name}: {capture['size_bytes']} bytes", flush=True)
        report["status"] = "pass_visual_diagnostic_captured"
        report["all_views_nonblank"] = all(bool(item["nonblank"]) for item in report["views"])
    except Exception as error:
        report["status"] = "fail_visual_diagnostic_capture"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (output_dir / "diagnostic_manifest.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        # Deliberately do not call close: this Isaac build can terminate the
        # interpreter before final receipts flush.  Process exit releases Kit.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
