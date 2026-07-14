"""Aggregate per-layout stage geometry and multiview evidence for L0-L9."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
SCENE_ROOT = ROOT / "isaaclab_high_fidelity_scenes"
ARTIFACT_ROOT = ROOT / "paper_notes" / "t32_rivermark_layout_family_20260712"
DEFAULT_OUTPUT = ARTIFACT_ROOT / "rivermark_layout_family_live_validation_summary.json"
DEFAULT_HUMAN_REVIEW = ARTIFACT_ROOT / "rivermark_layout_family_human_multiview_review.json"
FAMILY_CONTACT_SHEET = SCENE_ROOT / "rivermark_layout_family_l0_l9_multiview_contact_sheet.png"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _family_contact_sheet(contact_paths: list[tuple[str, Path]]) -> None:
    tile_width, image_height, label_height = 1920, 360, 28
    tile_height = image_height + label_height
    canvas = Image.new("RGB", (tile_width * 2, tile_height * 5), (22, 22, 22))
    draw = ImageDraw.Draw(canvas)
    for ordinal, (layout_id, path) in enumerate(contact_paths):
        image = Image.open(path).convert("RGB")
        image.thumbnail((tile_width, image_height), Image.Resampling.LANCZOS)
        column, row = ordinal % 2, ordinal // 2
        x = column * tile_width + (tile_width - image.width) // 2
        y = row * tile_height + label_height
        draw.text((column * tile_width + 10, row * tile_height + 6), layout_id, fill=(240, 240, 240))
        canvas.paste(image, (x, y))
    FAMILY_CONTACT_SHEET.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(FAMILY_CONTACT_SHEET)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--human-review", type=Path, default=DEFAULT_HUMAN_REVIEW)
    args = parser.parse_args()
    human_review = _read(args.human_review.resolve())
    reviewed = {
        str(row.get("layout_id")): bool(row.get("passed"))
        for row in human_review.get("layouts") or []
    }
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    contact_paths: list[tuple[str, Path]] = []
    for index in range(10):
        layout_id = f"L{index}"
        title = f"hi_fi_search_rescue_rivermark_layout_{layout_id.lower()}"
        geometry_path = ARTIFACT_ROOT / f"{layout_id}_final_stage_collision_bounds_audit.json"
        capture_path = SCENE_ROOT / f"high_fidelity_search_rescue_isaacsim_capture_summary_{layout_id.lower()}.json"
        contact_path = SCENE_ROOT / title / f"{title}_multiview_contact_sheet.png"
        geometry = _read(geometry_path)
        capture = _read(capture_path)
        geometry_pass = (
            geometry.get("gate_status") == "pass_final_stage_geometry_bounds_live_guard_pending"
            and geometry.get("final_stage_bounds_extracted") is True
            and not list(geometry.get("errors") or [])
        )
        capture_pass = (
            capture.get("gate_status") == "pass_multiview_pixel_guard_human_review_pending"
            and int(capture.get("captured_view_count", 0)) == 8
            and bool(capture.get("all_views_nonblank"))
            and contact_path.is_file()
        )
        if not geometry_pass:
            errors.append(f"{layout_id}: final-stage geometry audit missing or failed")
        if not capture_pass:
            errors.append(f"{layout_id}: eight-view pixel/contact-sheet audit missing or failed")
        if contact_path.is_file():
            contact_paths.append((layout_id, contact_path))
        rows.append({
            "layout_id": layout_id,
            "geometry_audit": str(geometry_path.relative_to(ROOT)),
            "geometry_audit_sha256": _sha256(geometry_path) if geometry_path.is_file() else None,
            "geometry_passed": geometry_pass,
            "capture_summary": str(capture_path.relative_to(ROOT)),
            "capture_summary_sha256": _sha256(capture_path) if capture_path.is_file() else None,
            "captured_view_count": int(capture.get("captured_view_count", 0)),
            "multiview_pixel_guard_passed": capture_pass,
            "contact_sheet": str(contact_path.relative_to(ROOT)),
            "contact_sheet_sha256": _sha256(contact_path) if contact_path.is_file() else None,
            "human_review_passed": reviewed.get(layout_id, False),
        })
    if len(contact_paths) == 10:
        _family_contact_sheet(contact_paths)
    else:
        errors.append("family contact sheet requires all ten per-layout contact sheets")
    machine_pass = not errors
    human_pass = len(reviewed) == 10 and all(reviewed.get(f"L{index}", False) for index in range(10))
    payload = {
        "schema": "md_qd_swarm_t32_rivermark_layout_family_live_validation_v1",
        "layout_version": "t32_rivermark_layout_family_v3_20260712",
        "reference_scoring_extent_m": [92.0, 92.0],
        "layout_extent_m": [108.0, 108.0],
        "layout_not_smaller_than_reference": True,
        "layouts": rows,
        "layout_count": len(rows),
        "captured_screenshot_count": sum(row["captured_view_count"] for row in rows),
        "machine_geometry_and_multiview_passed": machine_pass,
        "human_multiview_review_passed": human_pass,
        "family_contact_sheet": str(FAMILY_CONTACT_SHEET.relative_to(ROOT)),
        "family_contact_sheet_sha256": _sha256(FAMILY_CONTACT_SHEET) if FAMILY_CONTACT_SHEET.is_file() else None,
        "live_contact_trajectory_guard_passed": False,
        "target_legality_visibility_leakage_passed": False,
        "errors": errors,
        "gate_status": (
            "pass_geometry_multiview_human_review_live_target_guards_pending"
            if machine_pass and human_pass
            else "pass_machine_geometry_and_multiview_human_review_pending"
            if machine_pass
            else "fail_layout_family_geometry_or_multiview"
        ),
        "rule": "Screenshots and static final-stage bounds never substitute for target legality or live contact/trajectory/video evidence.",
    }
    _write_json(args.output.resolve(), payload)
    print(json.dumps({
        "gate_status": payload["gate_status"],
        "screenshot_count": payload["captured_screenshot_count"],
        "errors": errors,
    }, indent=2))
    return 0 if machine_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
