from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from md_qd_swarm.native_evidence import NativeEvidenceError


def _module():
    path = Path(__file__).parents[1] / "tools" / "native_target_capacity_audit.py"
    spec = importlib.util.spec_from_file_location("native_target_capacity_audit", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load native target capacity audit")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_capacity_matrix_is_63_rows_and_does_not_relax_64_cluster_geometry() -> None:
    audit = _module()
    rows = audit._conditions()
    assert len(rows) == 63
    clustered_64 = [row for row in rows if row[0] == 64 and row[1] == "clustered"]
    assert len(clustered_64) == 3
    assert {row[5] for row in clustered_64} == {6.0}
    assert {row[4] for row in clustered_64} == {4}
    assert {row[6] for row in clustered_64} == {1.0}
    mixed_32 = [
        row
        for row in rows[:54]
        if row[0] == 32 and row[1] == "mixed" and row[2] == "balanced-3d"
    ]
    assert len(mixed_32) == 3
    assert {row[4] for row in mixed_32} == {8}
    assert {row[5] for row in mixed_32} == {6.0}
    assert {row[6] for row in mixed_32} == {0.5}


def test_center_capacity_scope_uses_exact_unique_seeds() -> None:
    audit = _module()
    rows = audit._selected_conditions("center32", 999, [2001, 2002, 4001])
    assert [seed for seed, _condition in rows] == [2001, 2002, 4001]
    assert {condition for _seed, condition in rows} == {audit._CENTER_32}

    with pytest.raises(NativeEvidenceError, match="requires --seeds"):
        audit._selected_conditions("center32", 999, None)
    with pytest.raises(NativeEvidenceError, match="must be unique"):
        audit._selected_conditions("center32", 999, [2001, 2001])
    with pytest.raises(NativeEvidenceError, match="only valid"):
        audit._selected_conditions("matrix", 999, [2001])


def test_matrix_capacity_scope_keeps_legacy_seed_offset() -> None:
    audit = _module()
    rows = audit._selected_conditions("matrix", 100, None)
    assert len(rows) == 63
    assert rows[0][0] == 100
    assert rows[-1][0] == 162
