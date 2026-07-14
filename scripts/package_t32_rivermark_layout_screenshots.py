"""Package the verified L0-L9 eight-view evidence with content hashes.

This tool copies exactly the eight canonical static views for every frozen
layout into one flat, review-friendly directory.  It deliberately does not
render, resize, recompress, or synthesize images: the package remains a
lossless, hash-bound copy of the captured evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = ROOT / "isaaclab_high_fidelity_scenes"
DEFAULT_OUTPUT_DIR = (
    ROOT / "paper_notes" / "t32_rivermark_layout_family_20260712" / "visual_evidence_80_views"
)
LAYOUT_IDS = tuple(f"L{ordinal}" for ordinal in range(10))
VIEW_NAMES = (
    "overview_oblique",
    "top",
    "south_to_north",
    "north_to_south",
    "west_to_east",
    "east_to_west",
    "launch_zone_low",
    "cross_street_low",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, dir=destination.parent) as handle:
        temporary = Path(handle.name)
    try:
        shutil.copyfile(source, temporary)
        shutil.copystat(source, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def _source_path(source_root: Path, layout_id: str, view_name: str) -> Path:
    layout_dir = source_root / f"hi_fi_search_rescue_rivermark_layout_{layout_id.lower()}"
    return layout_dir / f"hi_fi_search_rescue_rivermark_layout_{layout_id.lower()}_{view_name}.png"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--layout-ids", nargs="+", default=list(LAYOUT_IDS))
    args = parser.parse_args()

    source_root = args.source_root.resolve()
    output_dir = args.output_dir.resolve()
    layout_ids = [str(value).upper() for value in args.layout_ids]
    if len(layout_ids) != len(set(layout_ids)):
        raise ValueError("layout IDs must be unique")
    invalid = sorted(set(layout_ids).difference(LAYOUT_IDS))
    if invalid:
        raise ValueError(f"only frozen L0-L9 layouts are accepted, got {invalid}")

    expected_count = len(layout_ids) * len(VIEW_NAMES)
    rows: list[dict[str, str]] = []
    missing: list[str] = []
    for layout_id in layout_ids:
        for view_name in VIEW_NAMES:
            source = _source_path(source_root, layout_id, view_name)
            if not source.is_file():
                missing.append(str(source))
                continue
            destination = output_dir / f"{layout_id}_{view_name}.png"
            _atomic_copy(source, destination)
            source_hash = _sha256(source)
            destination_hash = _sha256(destination)
            if source_hash != destination_hash:
                raise RuntimeError(f"hash mismatch after copy: {source} -> {destination}")
            rows.append(
                {
                    "layout_id": layout_id,
                    "view_name": view_name,
                    "source": str(source.relative_to(ROOT)),
                    "destination": destination.name,
                    "sha256": source_hash,
                }
            )

    if missing:
        raise FileNotFoundError("missing canonical screenshot(s):\n" + "\n".join(missing))
    if len(rows) != expected_count:
        raise RuntimeError(f"packaged {len(rows)}/{expected_count} requested screenshots")

    payload = {
        "schema": "md_qd_swarm_t32_rivermark_layout_visual_evidence_v1",
        "layout_version": "t32_rivermark_layout_family_v3_20260712",
        "capture_scope": "static_multiview_geometry_evidence_only",
        "claim_boundary": (
            "These 80 static frames evidence scene composition and human visual review. "
            "They do not establish live-flight contact safety, target visibility, reachability, "
            "or method performance."
        ),
        "layout_ids": layout_ids,
        "views_per_layout": list(VIEW_NAMES),
        "expected_screenshot_count": expected_count,
        "packaged_screenshot_count": len(rows),
        "hash_verified": True,
        "screenshots": rows,
        "gate_status": "pass_packaged_hash_verified_static_multiview_evidence",
    }
    _write_json(output_dir / "screenshot_index.json", payload)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "packaged_screenshot_count": len(rows),
                "gate_status": payload["gate_status"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
