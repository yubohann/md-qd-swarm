"""Static smoke for framework-owned evaluator semantic-marker tagging."""

from __future__ import annotations

import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts" / "s4_s5_city_rescue_sensor_mounts.py"


def main() -> int:
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
    target = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "spawn_evaluator_semantic_target_markers"
    )
    sphere_calls = [
        node
        for node in ast.walk(target)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "SphereCfg"
    ]
    assert len(sphere_calls) == 1
    source = SOURCE.read_text(encoding="utf-8")
    assert "from isaacsim.core.utils.semantics import add_labels" in source
    assert 'add_labels(prim, labels=["rescue_target"], instance_name="class")' in source
    assert source.count("stage_utils.update_stage()") == 2
    assert "semantic_tags=[" not in ast.get_source_segment(source, sphere_calls[0])
    assert "isaacsim.core.utils.semantics.add_labels.LabelsAPI.class" in source
    print(json.dumps({"result": "pass", "labels_api_and_stage_refresh_bound": True}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
