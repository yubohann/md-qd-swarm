"""Protocol tests for persistent P07 collection planning."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "run_hm3d_p07_persistent_collection.py"
)


def _module():
    spec = importlib.util.spec_from_file_location("persistent_collection_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_persistent_plan_requires_unique_outputs_and_keeps_isaac_flags_outer(
    tmp_path: Path,
) -> None:
    module = _module()
    output = tmp_path / "run.json"
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "schema_version": module.PLAN_SCHEMA_VERSION,
                "runs": [
                    {
                        "run_id": "run0",
                        "runner_arguments": ["--output", str(output), "--headless"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="shared Isaac application"):
        module._load_plan(plan)


def test_persistent_plan_reads_multiple_worker_runs(tmp_path: Path) -> None:
    module = _module()
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "schema_version": module.PLAN_SCHEMA_VERSION,
                "runs": [
                    {"run_id": "run0", "runner_arguments": ["--output", str(tmp_path / "a")]},
                    {"run_id": "run1", "runner_arguments": ["--output", str(tmp_path / "b")]},
                ],
            }
        ),
        encoding="utf-8",
    )

    runs = module._load_plan(plan)

    assert [run.run_id for run in runs] == ["run0", "run1"]
    assert len({run.output_path for run in runs}) == 2


def test_persistent_collection_fails_fast_after_a_worker_error() -> None:
    source = SCRIPT.read_text(encoding="utf-8")

    assert "if exit_code != 0:" in source
    assert '"aborted_episode_count": len(runs) - len(rows)' in source
    assert '"status": "COLLECTION_RUN_STARTED"' in source
