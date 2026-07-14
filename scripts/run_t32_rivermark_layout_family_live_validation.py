"""Run export, final-stage geometry audit, and multiview capture per layout.

The runner is intentionally limited to scene construction evidence. It does
not generate target manifests, run trajectories, or authorize training.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ISAACLAB = ROOT.parents[2] / "isaaclab.bat"
SCENE_ROOT = ROOT / "isaaclab_high_fidelity_scenes"
ARTIFACT_ROOT = ROOT / "paper_notes" / "t32_rivermark_layout_family_20260712"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def _run(command: list[str], log_path: Path) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    return {
        "command": command,
        "exit_code": int(completed.returncode),
        "log": str(log_path.relative_to(ROOT)),
    }


def _layout_paths(layout_id: str) -> dict[str, Path]:
    title = f"hi_fi_search_rescue_rivermark_layout_{layout_id.lower()}"
    return {
        "scene": SCENE_ROOT / title / f"{title}.usda",
        "contact_sheet": SCENE_ROOT / title / f"{title}_multiview_contact_sheet.png",
        "geometry_audit": ARTIFACT_ROOT / f"{layout_id}_final_stage_collision_bounds_audit.json",
        "capture_summary": SCENE_ROOT / f"high_fidelity_search_rescue_isaacsim_capture_summary_{layout_id.lower()}.json",
    }


def _validate_layout(layout_id: str, width: int, height: int, warmup_frames: int) -> dict[str, Any]:
    logs = ARTIFACT_ROOT / "live_validation_logs"
    steps: dict[str, Any] = {}
    steps["export"] = _run(
        [
            str(ISAACLAB), "-p", "scripts/build_high_fidelity_search_rescue_scenes.py",
            "--scene", "layout", "--layout-id", layout_id,
            "--output-dir", "isaaclab_high_fidelity_scenes",
        ],
        logs / f"{layout_id}_export.log",
    )
    if steps["export"]["exit_code"] == 0:
        steps["geometry_audit"] = _run(
            [
                str(ISAACLAB), "-p", "scripts/audit_t32_rivermark_layout_usd_stage.py",
                "--layout-id", layout_id,
            ],
            logs / f"{layout_id}_geometry_audit.log",
        )
    else:
        steps["geometry_audit"] = {"exit_code": None, "skipped": "export_failed"}
    if steps["export"]["exit_code"] == 0:
        steps["multiview_capture"] = _run(
            [
                str(ISAACLAB), "-p", "scripts/capture_high_fidelity_scene_overviews.py",
                "--scene", "layout", "--layout-id", layout_id,
                "--width", str(width), "--height", str(height),
                "--warmup-frames", str(warmup_frames),
            ],
            logs / f"{layout_id}_multiview_capture.log",
        )
    else:
        steps["multiview_capture"] = {"exit_code": None, "skipped": "export_failed"}
    paths = _layout_paths(layout_id)
    geometry = json.loads(paths["geometry_audit"].read_text(encoding="utf-8")) if paths["geometry_audit"].is_file() else {}
    capture = json.loads(paths["capture_summary"].read_text(encoding="utf-8")) if paths["capture_summary"].is_file() else {}
    artifacts = {
        key: {
            "path": str(path.relative_to(ROOT)),
            "exists": path.is_file(),
            "sha256": _sha256(path) if path.is_file() else None,
        }
        for key, path in paths.items()
    }
    passed = (
        all(step.get("exit_code") == 0 for step in steps.values())
        and geometry.get("gate_status") == "pass_final_stage_geometry_bounds_live_guard_pending"
        and capture.get("gate_status") == "pass_multiview_pixel_guard_human_review_pending"
        and int(capture.get("captured_view_count", 0)) == 8
        and all(row["exists"] for row in artifacts.values())
    )
    return {
        "layout_id": layout_id,
        "steps": steps,
        "artifacts": artifacts,
        "geometry_gate": geometry.get("gate_status"),
        "multiview_gate": capture.get("gate_status"),
        "captured_view_count": int(capture.get("captured_view_count", 0)),
        "machine_visual_geometry_passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout-ids", nargs="+", default=[f"L{index}" for index in range(10)])
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--warmup-frames", type=int, default=8)
    parser.add_argument("--output", type=Path, default=ARTIFACT_ROOT / "rivermark_layout_family_live_validation_summary.json")
    args = parser.parse_args()
    layout_ids = [str(value).upper() for value in args.layout_ids]
    invalid = sorted(set(layout_ids) - {f"L{index}" for index in range(10)})
    if invalid:
        raise ValueError(f"unknown layout IDs: {invalid}")
    # Four concurrent RTX capture processes produced a renderer startup crash
    # on the 24 GiB RTX 4090. Non-rendering rollout concurrency is piloted
    # separately from this capture-specific cap.
    workers = max(1, min(int(args.max_workers), 3, len(layout_ids)))
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_validate_layout, layout_id, args.width, args.height, args.warmup_frames): layout_id
            for layout_id in layout_ids
        }
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            rows.append(row)
            print(json.dumps({"layout_id": row["layout_id"], "passed": row["machine_visual_geometry_passed"]}), flush=True)
    rows.sort(key=lambda row: int(row["layout_id"][1:]))
    passed = len(rows) == len(layout_ids) and all(row["machine_visual_geometry_passed"] for row in rows)
    payload = {
        "schema": "md_qd_swarm_t32_rivermark_layout_family_live_validation_v1",
        "layout_ids": layout_ids,
        "maximum_parallel_isaac_processes": workers,
        "layouts": rows,
        "machine_visual_geometry_pass_count": sum(bool(row["machine_visual_geometry_passed"]) for row in rows),
        "expected_layout_count": len(layout_ids),
        "expected_screenshot_count": 8 * len(layout_ids),
        "captured_screenshot_count": sum(int(row["captured_view_count"]) for row in rows),
        "human_multiview_review_passed": False,
        "live_contact_trajectory_guard_passed": False,
        "target_legality_visibility_leakage_passed": False,
        "gate_status": "pass_machine_geometry_and_multiview_human_live_guards_pending" if passed else "fail_machine_geometry_or_multiview",
        "rule": "Machine geometry and pixel guards do not prove live contact safety, target legality, or human-reviewed non-interpenetration.",
    }
    _write_json(args.output.resolve(), payload)
    print(json.dumps({"gate_status": payload["gate_status"], "pass_count": payload["machine_visual_geometry_pass_count"]}, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
