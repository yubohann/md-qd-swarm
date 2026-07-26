from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _module():
    path = Path(__file__).parents[1] / "tools" / "merge_native_n1_batches.py"
    spec = importlib.util.spec_from_file_location("merge_native_n1_batches", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _batch(start: int, end: int, total: int = 4) -> dict:
    rows = []
    for resolution in ("coarse", "medium", "fine"):
        for index in range(start, end):
            rows.append(
                {
                    "resolution_id": resolution,
                    "target_id": f"target-{index}",
                }
            )
    return {
        "schema": "md-qd-swarm.native-n1-diagnostic-sweep.v3",
        "formal": False,
        "source_revision": "a" * 40,
        "source_tree_clean": True,
        "tool_sha256": "b" * 64,
        "scan_sha256": "c" * 64,
        "scenario_hash": "d" * 64,
        "seed": 2001,
        "geometry_evidence_kind": "native-mesh-voxel-raycast-v1",
        "claim_boundary": {"native_collider_raycast": True},
        "sampling": {"target_batch": {"start": start, "end": end, "total": total}},
        "resolutions": rows,
        "camera": {
            "semantic_target_ids": [index],
            "semantic_target_ids_observed": [index],
        },
        "stage_evidence": {"target_prim_count": end - start},
    }


def test_merge_requires_complete_disjoint_target_cover(tmp_path: Path) -> None:
    module = _module()
    first = _batch(0, 2)
    second = _batch(2, 4)
    first_path = tmp_path / "first.json"
    second_path = tmp_path / "second.json"
    first_path.write_text(json.dumps(first), encoding="utf-8")
    second_path.write_text(json.dumps(second), encoding="utf-8")
    merged = module.merge_batches([first_path, second_path])
    assert len(merged["resolutions"]) == 12
    assert merged["sampling"]["target_batch"] == {"start": 0, "end": 4, "total": 4}

    gap_path = tmp_path / "gap.json"
    gap_path.write_text(json.dumps(_batch(3, 4)), encoding="utf-8")
    with pytest.raises(RuntimeError, match="cover"):
        module.merge_batches([first_path, gap_path])
