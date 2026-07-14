"""Audit E8 city public/private manifests for hidden-target leakage.

The formal city policy is only allowed to load the public mission manifest.
Hidden target xyz, target heights/offsets, reference waypoints, and route helper
geometry are evaluator-only.  This audit intentionally scans both structure and
exact numeric triples so a future refactor cannot accidentally reintroduce the
old full-manifest side channel.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CITY_DIR = ROOT / "isaaclab_high_fidelity_scenes" / "hi_fi_search_rescue_rivermark_city"
DEFAULT_PUBLIC_MANIFEST = CITY_DIR / "hi_fi_search_rescue_rivermark_city_public_mission_manifest.json"
DEFAULT_HIDDEN_MANIFEST = CITY_DIR / "hi_fi_search_rescue_rivermark_city_evaluator_hidden_targets.json"
DEFAULT_SOURCE_MANIFEST = CITY_DIR / "hi_fi_search_rescue_rivermark_city_manifest.json"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "s4_s5_e8_city_manifest_leakage_audit_20260628"

FORBIDDEN_PUBLIC_KEYS = {
    "targets",
    "target_ground_zs",
    "target_offsets_above_ground_m",
    "waypoints",
    "debug_marker_prims",
    "formal_training_hidden_debug_prims",
}

FORBIDDEN_POLICY_FIELDS = {
    "policy_input_target_coordinates",
    "direct_target_coordinate_access_by_policy",
    "target_xyz",
    "target_x",
    "target_y",
    "target_z",
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _resolve_manifest_path(path_value: Any, *, base_dir: Path) -> Path:
    path = Path(str(path_value))
    if path.is_absolute():
        return path
    candidate = (base_dir / path).resolve()
    if candidate.exists():
        return candidate
    return (ROOT / path).resolve()


def _walk(value: Any, *, path: str = "$") -> list[tuple[str, Any]]:
    rows: list[tuple[str, Any]] = [(path, value)]
    if isinstance(value, dict):
        for key, child in value.items():
            rows.extend(_walk(child, path=f"{path}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            rows.extend(_walk(child, path=f"{path}[{index}]"))
    return rows


def _numeric_triples(value: Any, *, path: str = "$") -> list[dict[str, Any]]:
    triples: list[dict[str, Any]] = []
    if isinstance(value, list):
        if len(value) >= 3 and all(isinstance(item, (int, float)) for item in value[:3]):
            triples.append({"path": path, "xyz": [float(value[0]), float(value[1]), float(value[2])]})
        for index, child in enumerate(value):
            triples.extend(_numeric_triples(child, path=f"{path}[{index}]"))
    elif isinstance(value, dict):
        for key, child in value.items():
            triples.extend(_numeric_triples(child, path=f"{path}.{key}"))
    return triples


def _triple_close(a: list[float], b: list[float], tol: float) -> bool:
    return all(math.isclose(float(x), float(y), abs_tol=tol, rel_tol=0.0) for x, y in zip(a[:3], b[:3]))


def audit_manifest_leakage(
    *,
    public_manifest_path: Path,
    hidden_manifest_path: Path,
    source_manifest_path: Path,
    output_dir: Path,
    coordinate_tolerance_m: float,
) -> dict[str, Any]:
    public = _read_json(public_manifest_path)
    hidden = _read_json(hidden_manifest_path)
    source = _read_json(source_manifest_path)

    hidden_targets = hidden.get("targets") if isinstance(hidden.get("targets"), list) else []
    hidden_target_triples = [
        [float(item[0]), float(item[1]), float(item[2])]
        for item in hidden_targets
        if isinstance(item, list) and len(item) >= 3
    ]

    public_rows = _walk(public)
    forbidden_key_hits: list[dict[str, Any]] = []
    forbidden_policy_field_hits: list[dict[str, Any]] = []
    for path, value in public_rows:
        key = path.rsplit(".", 1)[-1]
        if key in FORBIDDEN_PUBLIC_KEYS:
            forbidden_key_hits.append({"path": path, "key": key})
        if key in FORBIDDEN_POLICY_FIELDS:
            forbidden_policy_field_hits.append({"path": path, "key": key, "value": value})

    public_triples = _numeric_triples(public)
    coordinate_hits: list[dict[str, Any]] = []
    for triple in public_triples:
        xyz = triple["xyz"]
        for target_index, target_xyz in enumerate(hidden_target_triples):
            if _triple_close(xyz, target_xyz, coordinate_tolerance_m):
                coordinate_hits.append(
                    {
                        "public_path": triple["path"],
                        "public_xyz": xyz,
                        "target_index": target_index,
                        "hidden_target_xyz": target_xyz,
                    }
                )

    source_mission = source.get("mission_semantics") if isinstance(source.get("mission_semantics"), dict) else {}
    source_has_hidden_targets = isinstance(source_mission.get("targets"), list) and len(source_mission.get("targets")) > 0
    public_role_ok = public.get("manifest_role") == "policy_planner_training_public_input"
    hidden_role_ok = hidden.get("manifest_role") == "evaluator_only_hidden_target_truth"
    public_target_count = int(public.get("target_count", -1))
    hidden_target_count = int(hidden.get("target_count", -1))
    counts_ok = int(public.get("agent_count", -1)) == 8 and public_target_count == len(hidden_target_triples)
    hidden_counts_ok = hidden_target_count == len(hidden_target_triples) and hidden_target_count == public_target_count
    public_policy_flag_ok = bool(public.get("policy_may_load_this_file")) is True
    hidden_policy_flag_ok = bool(hidden.get("policy_may_load_this_file")) is False
    source_policy_flag_ok = bool(public.get("policy_must_not_load_source_scene_manifest")) is True
    public_has_source_manifest_path = "source_scene_manifest_path" in public

    gate_checks = {
        "public_manifest_exists": public_manifest_path.is_file(),
        "hidden_manifest_exists": hidden_manifest_path.is_file(),
        "source_manifest_exists": source_manifest_path.is_file(),
        "public_role_ok": public_role_ok,
        "hidden_role_ok": hidden_role_ok,
        "counts_ok": counts_ok,
        "hidden_counts_ok": hidden_counts_ok,
        "public_policy_flag_ok": public_policy_flag_ok,
        "hidden_policy_flag_ok": hidden_policy_flag_ok,
        "source_policy_flag_ok": source_policy_flag_ok,
        "source_full_manifest_contains_hidden_targets_and_is_not_policy_input": source_has_hidden_targets and source_policy_flag_ok,
        "public_manifest_does_not_expose_source_manifest_path": not public_has_source_manifest_path,
        "no_forbidden_public_keys": not forbidden_key_hits,
        "no_forbidden_policy_fields": not forbidden_policy_field_hits,
        "no_hidden_target_coordinate_triples_in_public_manifest": not coordinate_hits,
    }
    gate_status = "pass" if all(bool(value) for value in gate_checks.values()) else "fail"

    payload = {
        "schema": "md_qd_swarm_s4_s5_e8_city_manifest_leakage_audit_v1",
        "change_id": "s4_s5_e8_city_manifest_leakage_audit_20260628",
        "gate_status": gate_status,
        "public_manifest": str(public_manifest_path),
        "hidden_manifest": str(hidden_manifest_path),
        "source_manifest": str(source_manifest_path),
        "coordinate_tolerance_m": float(coordinate_tolerance_m),
        "gate_checks": gate_checks,
        "agent_count": public.get("agent_count"),
        "target_count_public_only": public.get("target_count"),
        "hidden_target_count": len(hidden_target_triples),
        "forbidden_key_hits": forbidden_key_hits,
        "forbidden_policy_field_hits": forbidden_policy_field_hits,
        "hidden_target_coordinate_hits_in_public_manifest": coordinate_hits,
        "claim_boundary": (
            "Pass means the public manifest does not expose hidden target xyz or reference "
            "route/waypoint lists. It does not prove runtime observations are leakage-free; "
            "E8B/E8G must still log actor observation audits."
        ),
    }
    _write_json(output_dir / "manifest_leakage_report.json", payload)
    _write_json(output_dir / "gate_decision.json", payload)
    return payload


def audit_manifest_index(
    *,
    manifest_index_path: Path,
    output_dir: Path,
    coordinate_tolerance_m: float,
) -> dict[str, Any]:
    manifest_index_path = manifest_index_path.resolve()
    manifest_index = _read_json(manifest_index_path)
    base_dir = manifest_index_path.parent
    layout_reports: list[dict[str, Any]] = []
    hard_failures: list[str] = []

    manifests = list(manifest_index.get("manifests") or [])
    for index, row in enumerate(manifests):
        layout_id = str(row.get("layout_id") or f"layout_{index:03d}")
        public_manifest = row.get("public_manifest")
        hidden_manifest = row.get("hidden_manifest")
        source_manifest = row.get("audit_scene_manifest")
        if not public_manifest or not hidden_manifest or not source_manifest:
            hard_failures.append(f"{layout_id}: missing public/hidden/audit_scene_manifest path")
            continue
        child_output_dir = output_dir / layout_id
        report = audit_manifest_leakage(
            public_manifest_path=_resolve_manifest_path(public_manifest, base_dir=base_dir),
            hidden_manifest_path=_resolve_manifest_path(hidden_manifest, base_dir=base_dir),
            source_manifest_path=_resolve_manifest_path(source_manifest, base_dir=base_dir),
            output_dir=child_output_dir,
            coordinate_tolerance_m=coordinate_tolerance_m,
        )
        layout_reports.append(report)
        if str(report.get("gate_status")) != "pass":
            hard_failures.append(f"{layout_id}: leakage gate {report.get('gate_status')}")

    forbidden_key_hit_count = sum(len(report.get("forbidden_key_hits") or []) for report in layout_reports)
    forbidden_policy_field_hit_count = sum(
        len(report.get("forbidden_policy_field_hits") or []) for report in layout_reports
    )
    coordinate_hit_count = sum(
        len(report.get("hidden_target_coordinate_hits_in_public_manifest") or []) for report in layout_reports
    )
    public_target_count_set = sorted({int(report.get("target_count_public_only") or 0) for report in layout_reports})
    hidden_target_count_set = sorted({int(report.get("hidden_target_count") or 0) for report in layout_reports})

    gate_checks = {
        "manifest_index_exists": manifest_index_path.is_file(),
        "manifest_index_has_layouts": len(manifests) > 0,
        "all_layouts_audited": len(layout_reports) == len(manifests),
        "all_layout_gates_pass": bool(layout_reports)
        and all(str(report.get("gate_status")) == "pass" for report in layout_reports),
        "no_forbidden_public_keys": forbidden_key_hit_count == 0,
        "no_forbidden_policy_fields": forbidden_policy_field_hit_count == 0,
        "no_hidden_target_coordinate_triples_in_public_manifest": coordinate_hit_count == 0,
        "public_hidden_target_counts_match": public_target_count_set == hidden_target_count_set,
    }
    if not all(bool(value) for value in gate_checks.values()):
        hard_failures.extend([key for key, value in gate_checks.items() if not bool(value)])

    payload = {
        "schema": "md_qd_swarm_s4_s5_e8_city_manifest_leakage_audit_index_v1",
        "change_id": "s4_s5_e8_city_manifest_leakage_audit_20260628_index",
        "gate_status": "pass" if all(bool(value) for value in gate_checks.values()) else "fail",
        "manifest_index": str(manifest_index_path),
        "coordinate_tolerance_m": float(coordinate_tolerance_m),
        "layout_count": len(layout_reports),
        "planned_layout_count": len(manifests),
        "layout_count_by_target_count": {
            str(target_count): sum(
                1 for report in layout_reports if int(report.get("target_count_public_only") or 0) == target_count
            )
            for target_count in public_target_count_set
        },
        "public_target_count_set": public_target_count_set,
        "hidden_target_count_set": hidden_target_count_set,
        "forbidden_key_hit_count": int(forbidden_key_hit_count),
        "forbidden_policy_field_hit_count": int(forbidden_policy_field_hit_count),
        "hidden_target_coordinate_hit_count": int(coordinate_hit_count),
        "gate_checks": gate_checks,
        "hard_failures": sorted(set(hard_failures)),
        "layouts": [
            {
                "public_manifest": report.get("public_manifest"),
                "hidden_manifest": report.get("hidden_manifest"),
                "source_manifest": report.get("source_manifest"),
                "gate_status": report.get("gate_status"),
                "target_count_public_only": report.get("target_count_public_only"),
                "hidden_target_count": report.get("hidden_target_count"),
                "forbidden_key_hit_count": len(report.get("forbidden_key_hits") or []),
                "forbidden_policy_field_hit_count": len(report.get("forbidden_policy_field_hits") or []),
                "hidden_target_coordinate_hit_count": len(
                    report.get("hidden_target_coordinate_hits_in_public_manifest") or []
                ),
            }
            for report in layout_reports
        ],
        "claim_boundary": (
            "Pass means every public manifest referenced by the target-density manifest index "
            "was checked against its paired evaluator-only hidden manifest and audit scene manifest. "
            "It does not prove runtime observations are leakage-free; live rows must still log actor observation audits."
        ),
    }
    _write_json(output_dir / "manifest_leakage_report.json", payload)
    _write_json(output_dir / "gate_decision.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-index", default="")
    parser.add_argument("--public-manifest", default=str(DEFAULT_PUBLIC_MANIFEST))
    parser.add_argument("--hidden-manifest", default=str(DEFAULT_HIDDEN_MANIFEST))
    parser.add_argument("--source-manifest", default=str(DEFAULT_SOURCE_MANIFEST))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--coordinate-tolerance-m", type=float, default=1.0e-6)
    args = parser.parse_args()

    if str(args.manifest_index).strip():
        payload = audit_manifest_index(
            manifest_index_path=Path(args.manifest_index),
            output_dir=Path(args.output_dir).resolve(),
            coordinate_tolerance_m=float(args.coordinate_tolerance_m),
        )
    else:
        payload = audit_manifest_leakage(
            public_manifest_path=Path(args.public_manifest).resolve(),
            hidden_manifest_path=Path(args.hidden_manifest).resolve(),
            source_manifest_path=Path(args.source_manifest).resolve(),
            output_dir=Path(args.output_dir).resolve(),
            coordinate_tolerance_m=float(args.coordinate_tolerance_m),
        )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
