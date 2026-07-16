"""Static CPU smoke for the C3 planned/actual target sensor-tube contract.

The live runner imports AppLauncher at module import time, so this test uses
the Python AST rather than importing it.  It proves that the source retains
the evaluator-only actual-pose audit and that action_00 is fail-closed when
the actual fixed-default trajectory exposes any hidden target.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
FORCED = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
TARGETS = ROOT / "scripts" / "t32_city_lite_legal_free_space_targets.py"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _function(tree: ast.AST, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    return next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
        ),
        None,
    )


def _strings(node: ast.AST) -> set[str]:
    return {
        str(item.value)
        for item in ast.walk(node)
        if isinstance(item, ast.Constant) and isinstance(item.value, str)
    }


def _write_new(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError(f"refusing to overwrite smoke result: {path}")
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    runner_source = RUNNER.read_text(encoding="utf-8-sig")
    forced_source = FORCED.read_text(encoding="utf-8-sig")
    target_source = TARGETS.read_text(encoding="utf-8-sig")
    runner_tree, forced_tree = ast.parse(runner_source), ast.parse(forced_source)
    audit_fn = _function(runner_tree, "_audit_target_sensor_tube_from_live_poses")
    forced_main = _function(forced_tree, "main")
    audit_strings = _strings(audit_fn) if audit_fn is not None else set()
    forced_strings = _strings(forced_main) if forced_main is not None else set()

    checks = {
        "runner_actual_pose_audit_function_present": audit_fn is not None,
        "runner_actual_pose_audit_uses_shared_visibility_model": "evaluator_range_vertical_fov_line_of_sight_proxy_v1" in audit_strings,
        "runner_actual_pose_audit_never_emits_coordinates": "target_coordinates_emitted" in audit_strings
        and "sensor_pose_xyz" not in audit_strings
        and "target_xyz" not in audit_strings,
        "runner_report_persists_actual_sensor_tube_audit": "actual_target_sensor_tube_audit" in runner_source,
        "forced_default_requires_actual_sensor_tube_audit": "fixed_default_actual_sensor_tube_audit_present" in forced_strings,
        "forced_default_fails_when_any_target_visible": "fixed_default_actual_sensor_tube_exclusion" in forced_strings
        and "first_visible_target_count" in forced_source,
        "nondefault_actions_not_subject_to_default_exclusion": "fixed_default_exclusion_required" in forced_source
        and "int(args.action_index) == 0" in forced_source,
        "sampler_binds_live_visibility_predicate": "target_visibility_predicate_source" in target_source,
        "sampler_requires_nondefault_sensor_witness": "all_targets_have_nondefault_public_sensor_visibility_witness" in target_source,
        "runner_has_explicit_target_free_reference_mode": "--city-lite-target-free-default-reference-mode" in runner_source,
        "target_free_reference_cannot_early_stop_on_zero_targets": "len(targets) > 0" in runner_source
        and "target_free_default_reference_mode" in runner_source,
        "sampler_has_actual_default_trace_v5_contract": "ACTUAL_TRACE_VERSION" in target_source
        and "_actual_default_reference_routes" in target_source
        and "actual_default_trace_direct_detection_exclusion_passed" in target_source,
    }
    payload: dict[str, object] = {
        "schema": "md_qd_swarm_t32_c3_actual_sensor_tube_contract_smoke_v1",
        "source": {
            "runner": {"path": str(RUNNER), "sha256": _sha(RUNNER)},
            "forced_label": {"path": str(FORCED), "sha256": _sha(FORCED)},
            "target_sampler": {"path": str(TARGETS), "sha256": _sha(TARGETS)},
        },
        "checks": checks,
        "result": "pass" if all(checks.values()) else "fail",
        "isaac_started": False,
        "claim_boundary": "Static CPU contract audit only; it does not prove physical trajectory execution or paired performance.",
    }
    _write_new(args.output.resolve(), payload)
    print(json.dumps({"result": payload["result"], "checks": len(checks)}, sort_keys=True))
    return 0 if payload["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
