"""Rank official HM3D *train* scenes for later 3-D multi-UAV admission.

This is deliberately a cheap preliminary screen.  Official Matterport fields
describe ground-navigation annotations; neither their floor count nor their
area authorizes free flight.  A listed scene must still pass collision USD,
3-D ESDF, public sparse-range receiver placement, vertical free-flight
opportunity, control-boundary, and four-CF2X
runtime admission before it enters P07.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any


def _positive_int(row: dict[str, str], name: str) -> int:
    value = int(row[name])
    if value < 0:
        raise ValueError(f"metadata has negative {name} for {row.get('scene')}")
    return value


def _positive_float(row: dict[str, str], name: str) -> float:
    value = float(row[name])
    if value < 0.0:
        raise ValueError(f"metadata has negative {name} for {row.get('scene')}")
    return value


def _candidate_row(row: dict[str, str], glb: Path) -> dict[str, Any]:
    return {
        "scene_id": row["scene"],
        "official_split": row["split"],
        "source_glb": str(glb.resolve()),
        "source_glb_bytes": glb.stat().st_size,
        "num_floors": _positive_int(row, "num_floors"),
        "num_rooms": _positive_int(row, "num_rooms"),
        "navigable_area_m2": _positive_float(row, "navigable_area"),
        "floor_space_m2": _positive_float(row, "floor_space"),
        "metadata_caveat": (
            "Ground-navigation metadata only; flight volume, vertical connectivity, "
            "control margin and four-CF2X capacity remain unmeasured."
        ),
    }


def _rank(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: (
            -float(row["navigable_area_m2"]),
            -float(row["floor_space_m2"]),
            -int(row["num_rooms"]),
            str(row["scene_id"]),
        ),
    )


def screen_train_candidates(
    metadata_rows: list[dict[str, str]],
    train_glb_root: Path,
    *,
    minimum_room_count: int,
    first_admission_max_navigable_area_m2: float,
    shortlist_size: int,
) -> dict[str, Any]:
    """Create a metadata-only shortlist from exact locally installed train GLBs."""

    if minimum_room_count < 1 or shortlist_size < 1:
        raise ValueError("minimum room count and shortlist size must be positive")
    if first_admission_max_navigable_area_m2 <= 0.0:
        raise ValueError("first-admission area cap must be positive")
    if not train_glb_root.is_dir():
        raise FileNotFoundError(train_glb_root)

    candidates: list[dict[str, Any]] = []
    for row in metadata_rows:
        if row.get("split") != "train":
            continue
        scene_id = row.get("scene", "")
        scene_token = scene_id.split("-", 1)
        if len(scene_token) != 2 or not scene_token[1]:
            raise ValueError(f"invalid official scene ID: {scene_id!r}")
        glb = train_glb_root / scene_id / f"{scene_token[1]}.glb"
        if glb.is_file():
            candidates.append(_candidate_row(row, glb))
    if not candidates:
        raise ValueError("no official train metadata row matches an installed train GLB")

    single_floor = _rank([row for row in candidates if row["num_floors"] == 1])
    multi_floor = _rank([row for row in candidates if row["num_floors"] >= 2])
    if not single_floor or not multi_floor:
        raise ValueError("installed train assets lack required single- or multi-floor candidates")
    practical_single = [row for row in single_floor if row["num_rooms"] >= minimum_room_count]
    practical_multi = [
        row
        for row in multi_floor
        if row["num_rooms"] >= minimum_room_count
        and row["navigable_area_m2"] <= first_admission_max_navigable_area_m2
    ]
    if not practical_single or not practical_multi:
        raise ValueError("screening criteria leave no practical first runtime candidate")

    return {
        "schema_version": "hm3d-p07-candidate-screen-v1",
        "status": "METADATA_ONLY_PRELIMINARY_SCREEN_NOT_FLIGHT_ADMISSION",
        "source_scope": "official_hm3d_v0.2_train_only",
        "installed_train_scene_count": len(candidates),
        "selection_contract": {
            "minimum_room_count": minimum_room_count,
            "first_admission_max_navigable_area_m2": first_admission_max_navigable_area_m2,
            "shortlist_size": shortlist_size,
            "forbidden_inference": [
                "floor count is not vertical free-flight evidence",
                "navigable area is not a scene side length",
                "metadata admission is not four-CF2X capacity evidence",
            ],
        },
        "next_runtime_admission_order": {
            "single_floor_controller_calibration": practical_single[0],
            "multi_floor_primary": practical_multi[0],
            "largest_multi_floor_scale_stress": multi_floor[0],
        },
        "single_floor_shortlist": single_floor[:shortlist_size],
        "multi_floor_shortlist": multi_floor[:shortlist_size],
        "required_before_p07": [
            "collision USD and A-B-A reset",
            "3-D ESDF with control-boundary margin",
            "public sparse-range receiver and vertical free-flight admission",
            "four legal, separated CF2X start poses and simultaneous execution",
        ],
    }


def _write_new_json(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite candidate evidence: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--train-glb-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-room-count", type=int, default=12)
    parser.add_argument("--first-admission-max-navigable-area-m2", type=float, default=750.0)
    parser.add_argument("--shortlist-size", type=int, default=12)
    args = parser.parse_args()
    with args.metadata.expanduser().resolve().open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    payload = screen_train_candidates(
        rows,
        args.train_glb_root.expanduser().resolve(),
        minimum_room_count=args.minimum_room_count,
        first_admission_max_navigable_area_m2=args.first_admission_max_navigable_area_m2,
        shortlist_size=args.shortlist_size,
    )
    _write_new_json(args.output.expanduser().resolve(), payload)
    admission_order = payload["next_runtime_admission_order"]
    print(
        json.dumps(
            {
                "status": payload["status"],
                "multi_floor_primary": admission_order["multi_floor_primary"]["scene_id"],
                "output": str(args.output),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
