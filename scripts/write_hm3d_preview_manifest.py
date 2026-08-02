"""Write a provenance manifest for the six HM3D visual-review videos."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def video_info(path: Path) -> dict[str, object]:
    capture = cv2.VideoCapture(str(path))
    count = 0
    width = height = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        count += 1
        height, width = frame.shape[:2]
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    if count == 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"video cannot be decoded: {path}")
    return {
        "path": str(path),
        "sha256": sha256(path),
        "frames": count,
        "fps": fps,
        "resolution": [width, height],
        "readback_verified": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = {}
    with args.metadata.expanduser().resolve().open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["scene"] in {"00807-rsggHU7g7dh", "00821-eF36g7L6Z9M"}:
                metadata[row["scene"]] = row

    scenes = [
        ("00807-rsggHU7g7dh", "single_floor", Path("E:/asset/hm3d_preview_00807")),
        ("00821-eF36g7L6Z9M", "two_floor", Path("E:/asset/hm3d_preview_00821")),
    ]
    scene_rows = []
    for scene_id, selection, root in scenes:
        row = metadata[scene_id]
        conversion = json.loads((root / "conversion_manifest.json").read_text(encoding="utf-8"))
        route = root / "esdf_preview_routes_curated.json"
        scene_rows.append(
            {
                "scene_id": scene_id,
                "selection": selection,
                "official_metadata": {
                    "split": row["split"],
                    "num_floors": int(row["num_floors"]),
                    "num_rooms": int(row["num_rooms"]),
                    "navigable_area_m2": float(row["navigable_area"]),
                    "floor_space_m2": float(row["floor_space"]),
                },
                "source_glb": {
                    "path": conversion["source_glb"],
                    "sha256": conversion["source_glb_sha256"],
                },
                "converted_usd": {
                    "path": conversion["output_usd"],
                    "sha256": conversion["output_usd_sha256"],
                    "world_bounds_min_m": conversion["world_bounds_min_m"],
                    "world_bounds_max_m": conversion["world_bounds_max_m"],
                },
                "route_sheet": {
                    "path": str(route),
                    "sha256": sha256(route),
                    "status": "ENGINEERING_PREVIEW_ONLY",
                    "formal_route_admission": False,
                },
                "videos": {
                    "global": video_info(root / "source_views" / "global_overview.mp4"),
                    "uav_0_1_2_mosaic": video_info(root / "fpv_uav_0_1_2.mp4"),
                    "uav_3_4_5_mosaic": video_info(root / "fpv_uav_3_4_5.mp4"),
                },
            }
        )
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "schema_version": "hm3d-swarm-six-video-manifest-v1",
                "status": "ENGINEERING_PREVIEW_ONLY",
                "scenes": scene_rows,
                "vehicle_motion": "kinematic_visualisation",
                "trained_policy_rollout": False,
                "formal_result": False,
                "caveat": (
                    "These videos show real HM3D meshes with visual CF2X references and "
                    "target-free curated preview routes. They are not evidence of PhysX "
                    "collision admission, target confirmation, QD/RL/RFG performance, or benchmark "
                    "results."
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"manifest": str(output), "scenes": len(scene_rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
