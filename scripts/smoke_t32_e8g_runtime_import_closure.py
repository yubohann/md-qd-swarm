"""Fail-closed static import and symbol closure audit for the active E8g runner."""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
E8G_RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
GEOMETRY = ROOT / "method" / "t32_qd_rl" / "rivermark_full_city_geometry.py"
HELPERS = ROOT / "method" / "t32_qd_rl" / "e8g_active_helpers.py"
DEFAULT_OUTPUT = ROOT / "paper_notes" / "t32_plan19_c3_development_collection_20260712" / "e8g_runtime_import_closure_smoke_v1.json"
SCHEMA = "md_qd_swarm_t32_e8g_runtime_import_closure_smoke_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _symbols(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets if isinstance(target, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        temporary = Path(handle.name)
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def run(output: Path) -> dict[str, Any]:
    active_modules = {
        "e8g_runner": E8G_RUNNER,
        "geometry_module": GEOMETRY,
        "helper_module": HELPERS,
    }
    scripts_modules: list[str] = []
    expected = {
        "method.t32_qd_rl.rivermark_full_city_geometry": set(),
        "method.t32_qd_rl.e8g_active_helpers": set(),
    }
    archived: list[str] = []
    for module_name, module_path in active_modules.items():
        tree = ast.parse(module_path.read_text(encoding="utf-8-sig"), filename=str(module_path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            module = str(node.module)
            if (
                module.startswith("legacy_archives.")
                or ".legacy_archives." in module
                or module.startswith("_archive_t32.")
                or "._archive_t32." in module
            ):
                archived.append(f"{module_name}:{module}")
            if module == "scripts":
                scripts_modules.extend(alias.name for alias in node.names)
            elif module.startswith("scripts."):
                scripts_modules.append(module.removeprefix("scripts."))
            if module in expected:
                expected[module].update(alias.name for alias in node.names)
    providers = {
        "method.t32_qd_rl.rivermark_full_city_geometry": GEOMETRY,
        "method.t32_qd_rl.e8g_active_helpers": HELPERS,
    }
    missing_modules = sorted({module for module in scripts_modules if not (ROOT / "scripts" / f"{module}.py").is_file()})
    missing_symbols = {module: sorted(names - _symbols(providers[module])) for module, names in expected.items() if names - _symbols(providers[module])}
    from method.t32_qd_rl.rivermark_full_city_geometry import _box_mesh_vertices_and_faces, _city_kind

    vertices, face_counts, face_indices = _box_mesh_vertices_and_faces(
        [-1.0, -2.0, 0.0], [3.0, 5.0, 7.0], vertex_offset=8,
    )
    geometry_mesh_builder_passed = (
        len(vertices) == 8
        and len(face_counts) == 12
        and all(value == 3 for value in face_counts)
        and len(face_indices) == 36
        and min(face_indices) == 8
        and max(face_indices) == 15
    )
    geometry_path_routing_passed = (
        _city_kind("/World/StaticScene/RivermarkLayout/CollisionProxies/building_00_aabb") == "rivermark_city"
        and _city_kind("/World/StaticScene/City/Rivermark/legacy_building") == "rivermark_city"
        and _city_kind("/World/StaticScene/CityTaskObstacles/west_tower") == "public_task_obstacle"
        and _city_kind("/World/Materials/World_RivermarkLayout") is None
    )
    passed = (
        not missing_modules
        and not missing_symbols
        and not archived
        and geometry_mesh_builder_passed
        and geometry_path_routing_passed
    )
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass_e8g_runtime_import_closure" if passed else "fail_e8g_runtime_import_closure",
        "passed": passed,
        "isaac_started": False,
        "scripts_modules": sorted(set(scripts_modules)),
        "active_modules_checked": {name: str(path) for name, path in active_modules.items()},
        "missing_scripts_modules": missing_modules,
        "expected_active_helper_symbols": {module: sorted(names) for module, names in expected.items()},
        "missing_active_helper_symbols": missing_symbols,
        "archived_imports": archived,
        "geometry_mesh_builder_passed": geometry_mesh_builder_passed,
        "geometry_path_routing_passed": geometry_path_routing_passed,
        "source_hashes": {"e8g_runner": _sha(E8G_RUNNER), "geometry_module": _sha(GEOMETRY), "helper_module": _sha(HELPERS)},
        "claim_boundary": "Static import/symbol closure only; no Isaac process or scientific result was produced.",
    }
    _write(output.resolve(), payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run(args.output)
    print(json.dumps({"gate_status": result["gate_status"], "output": str(args.output.resolve())}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
