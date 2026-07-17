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
    semantic_keyword = next(keyword for keyword in sphere_calls[0].keywords if keyword.arg == "semantic_tags")
    assert ast.literal_eval(semantic_keyword.value) == [("class", "rescue_target")]
    source = SOURCE.read_text(encoding="utf-8")
    assert "Semantics.SemanticsAPI.Apply(prim" not in source
    assert "IsaacLab_SphereCfg.semantic_tags.class_rescue_target" in source
    print(json.dumps({"result": "pass", "framework_owned_semantic_tag": True}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
