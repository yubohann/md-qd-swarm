from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "screen_hm3d_p07_scene_candidates.py"
SPEC = importlib.util.spec_from_file_location("hm3d_scene_screening", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _metadata(scene: str, floors: int, rooms: int, area: float) -> dict[str, str]:
    return {
        "scene": scene,
        "split": "train",
        "num_floors": str(floors),
        "num_rooms": str(rooms),
        "navigable_area": str(area),
        "floor_space": str(area * 2.0),
    }


def _glb(root: Path, scene: str) -> None:
    token = scene.split("-", 1)[1]
    path = root / scene / f"{token}.glb"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"official-scene-placeholder")


def test_screen_uses_only_installed_official_train_rows_and_keeps_floor_claims_limited(
    tmp_path: Path,
) -> None:
    root = tmp_path / "train"
    rows = [
        _metadata("00001-single", 1, 14, 300.0),
        _metadata("00002-multi", 2, 20, 430.0),
        _metadata("00003-scale", 4, 40, 2000.0),
        _metadata("00004-missing", 2, 30, 500.0),
        {**_metadata("00005-val", 3, 30, 500.0), "split": "val"},
    ]
    for scene in ("00001-single", "00002-multi", "00003-scale"):
        _glb(root, scene)

    report = MODULE.screen_train_candidates(
        rows,
        root,
        minimum_room_count=12,
        first_admission_max_navigable_area_m2=750.0,
        shortlist_size=10,
    )

    assert report["installed_train_scene_count"] == 3
    admission = report["next_runtime_admission_order"]
    assert admission["single_floor_controller_calibration"]["scene_id"] == "00001-single"
    assert admission["multi_floor_primary"]["scene_id"] == "00002-multi"
    assert admission["largest_multi_floor_scale_stress"]["scene_id"] == "00003-scale"
    forbidden = report["selection_contract"]["forbidden_inference"]
    assert "floor count is not vertical free-flight evidence" in forbidden


def test_screen_fails_when_no_practical_multifloor_runtime_candidate_exists(tmp_path: Path) -> None:
    root = tmp_path / "train"
    rows = [_metadata("00001-single", 1, 14, 300.0), _metadata("00002-huge", 2, 20, 800.0)]
    for scene in ("00001-single", "00002-huge"):
        _glb(root, scene)
    with pytest.raises(ValueError, match="no practical first runtime candidate"):
        MODULE.screen_train_candidates(
            rows,
            root,
            minimum_room_count=12,
            first_admission_max_navigable_area_m2=750.0,
            shortlist_size=10,
        )
