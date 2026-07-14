"""Export target-independent public obstacle geometry from layout MapSpecs."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
LAYOUT_ROOT = ROOT / "paper_notes" / "t32_rivermark_layout_family_20260712" / "layouts"
OUTPUT_ROOT = ROOT / "paper_notes" / "t32_rivermark_layout_family_20260712" / "sarenv_public_geometry"


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-ids", nargs="+", default=[f"L{index}" for index in range(10)])
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    rows = []
    for layout_id in [str(value).upper() for value in args.layout_ids]:
        source = LAYOUT_ROOT / f"{layout_id}.json"
        layout = json.loads(source.read_text(encoding="utf-8"))
        if str(layout.get("layout_id")) != layout_id:
            raise ValueError(f"{layout_id}: source MapSpec ID mismatch")
        boxes = []
        for building in layout.get("buildings") or []:
            aabb = [float(value) for value in building["aabb_xyxy_m"]]
            boxes.append({
                "building_id": str(building["building_id"]),
                "min": [aabb[0], aabb[2], 0.0],
                "max": [aabb[1], aabb[3], float(building["height_m"])],
            })
        if not boxes:
            raise ValueError(f"{layout_id}: no public building boxes")
        payload = {
            "schema": "md_qd_swarm_s4_s5_opening_aware_city_geometry_v1",
            "geometry_source": "opening_aware_rivermark_layout_family_v3_public_MapSpec_AABB",
            "layout_id": layout_id,
            "layout_version": "t32_rivermark_layout_family_v3_20260712",
            "layout_hash": str(layout["layout_hash"]),
            "layout_mapspec": str(source.relative_to(ROOT)),
            "layout_mapspec_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "target_coordinates_used": False,
            "hard_block_boxes": boxes,
            "formal_scoring_volume_m": [
                *[float(value) for value in layout["world_bounds_xy_m"]],
                0.0,
                30.0,
            ],
            "claim_boundary": "Public target-independent geometry adapter only; not a target manifest, realism result, or method baseline.",
        }
        output = args.output_dir.resolve() / f"{layout_id}_public_geometry.json"
        _write(output, payload)
        rows.append({
            "layout_id": layout_id,
            "output": str(output.relative_to(ROOT)),
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "hard_block_box_count": len(boxes),
        })
    index = {
        "schema": "md_qd_swarm_t32_rivermark_sarenv_public_geometry_index_v1",
        "layout_version": "t32_rivermark_layout_family_v3_20260712",
        "layouts": rows,
        "target_coordinates_used": False,
        "gate_status": "pass_target_independent_public_geometry_export" if len(rows) == len(args.layout_ids) else "fail_public_geometry_export",
    }
    index_path = args.output_dir.resolve() / "index.json"
    _write(index_path, index)
    print(json.dumps({"gate_status": index["gate_status"], "layout_count": len(rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
