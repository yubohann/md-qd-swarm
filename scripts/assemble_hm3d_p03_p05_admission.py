"""Bind measured HM3D cohort evidence into fail-closed P03--P05 artifacts.

This assembler does not create measurements.  It validates the immutable
Isaac/PhysX JSON files already produced for the stratified train/validation
cohort, derives only aggregate fields required by the frozen preflight schema,
and refuses to overwrite an artifact or evidence manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.evaluation.hm3d_preflight import (
    METHOD_CORE,
    PREFLIGHT_ARTIFACT_SCHEMA_VERSION,
    PREFLIGHT_EVIDENCE_SCHEMA_VERSION,
    PREFLIGHT_PROTOCOL_SCHEMA_VERSION,
    load_preflight_protocol,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _write_new(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite measured artifact: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return _sha256(path)


def _envelope(*, phase: str, kind: str, origin: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": PREFLIGHT_ARTIFACT_SCHEMA_VERSION,
        "phase_id": phase,
        "kind": kind,
        "origin": origin,
        "measured": True,
        "synthetic": False,
        "denominator_complete": True,
        "payload": payload,
    }


def _artifact_ref(path: Path, *, phase: str, kind: str, origin: str) -> dict[str, str]:
    return {
        "phase_id": phase,
        "kind": kind,
        "origin": origin,
        "path": str(path.resolve()),
        "sha256": _sha256(path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs" / "hm3d" / "hm3d_formal_preflight_protocol.json")
    parser.add_argument("--p01", type=Path, required=True)
    parser.add_argument("--p02", type=Path, required=True)
    parser.add_argument("--train-admission", type=Path, required=True)
    parser.add_argument("--validation-admission", type=Path, required=True)
    parser.add_argument("--train-flight-space", type=Path, required=True)
    parser.add_argument("--validation-flight-space", type=Path, required=True)
    parser.add_argument("--train-depth", type=Path, required=True)
    parser.add_argument("--validation-depth", type=Path, required=True)
    parser.add_argument("--train-collision-replay", type=Path, required=True)
    parser.add_argument("--validation-collision-replay", type=Path, required=True)
    parser.add_argument("--p03-output", type=Path, required=True)
    parser.add_argument("--p04-output", type=Path, required=True)
    parser.add_argument("--p05-output", type=Path, required=True)
    parser.add_argument("--evidence-output", type=Path, required=True)
    return parser.parse_args()


def _scene_row(
    *,
    locked: dict[str, Any],
    admission: dict[str, Any],
    flight: dict[str, Any],
    depth: dict[str, Any],
    replay: dict[str, Any],
) -> dict[str, Any]:
    scene_id = admission.get("scene_id")
    if not isinstance(scene_id, str) or scene_id not in locked:
        raise ValueError("admission scene is absent from P01 lock")
    if admission.get("status") != "TARGET_OPPORTUNITY_AND_3D_COUNTERFACTUAL_COMPLETE":
        raise ValueError("target opportunity runner did not complete")
    if admission.get("synthetic") is not False or admission.get("evidence_class") != "real_runtime":
        raise ValueError("admission output is not measured runtime evidence")
    if admission.get("source_glb_sha256") != locked[scene_id]["sha256"]:
        raise ValueError("admission source geometry does not match P01")
    if flight.get("scene_id") != scene_id or depth.get("scene_id") != scene_id or replay.get("scene_id") != scene_id:
        raise ValueError("cohort evidence scene IDs disagree")
    if flight.get("source_glb_sha256") != locked[scene_id]["sha256"]:
        raise ValueError("flight-space source geometry does not match P01")
    if admission.get("flight_space_manifest_hash") != flight.get("flight_space_manifest_hash"):
        raise ValueError("admission and flight-space hashes disagree")
    if admission.get("collision_usd_sha256") != flight.get("collision_usd_sha256"):
        raise ValueError("admission and flight-space collision hashes disagree")
    if depth.get("collision_usd_sha256") != flight.get("collision_usd_sha256"):
        raise ValueError("depth and flight-space collision hashes disagree")
    if replay.get("collision_usd_sha256") != flight.get("collision_usd_sha256"):
        raise ValueError("collision replay and flight-space collision hashes disagree")
    if depth.get("mesh_collision_consistent") is not True:
        raise ValueError("aerial depth/PhysX consistency was not demonstrated")
    if replay.get("status") != "COLLISION_REPLAY_PASSED" or replay.get("passed") is not True:
        raise ValueError("CF2X collision replay did not pass")
    counterfactual = admission.get("fixed_altitude_counterfactual", {})
    vertical = admission.get("vertical_geometry_probe", {})
    opportunity = admission.get("target_opportunity", {})
    if counterfactual.get("run") is not True:
        raise ValueError("fixed-altitude counterfactual was not run")
    if opportunity.get("observable_targets") != opportunity.get("targets_total") or opportunity.get("zero_opportunity_targets") != 0:
        raise ValueError("target opportunity chain includes an unobservable target")
    if admission.get("method_private_truth_fields") != []:
        raise ValueError("admission output exposes target truth")
    # This is the renderer's measured invalid-depth fraction from the same
    # aerial audit.  It is a sampled visual-mesh-hole proxy, not a topological
    # assertion that a Matterport scan is globally watertight.
    mesh_hole_fraction = float(depth.get("invalid_depth_fraction"))
    return {
        "scene_id": scene_id,
        "source_geometry_sha256": locked[scene_id]["sha256"],
        "flight_space_manifest_hash": flight["flight_space_manifest_hash"],
        "representation": flight["representation"],
        "dimension": flight["dimension"],
        "resolution_m": flight["resolution_m"],
        "collision_geometry_sha256": flight["collision_usd_sha256"],
        "free_flight_validated": True,
        "generator_version": flight["generator_version"],
        "vehicle_clearance_m": flight["vehicle_clearance_m"],
        "vertical_span_m": flight["flight_space"]["vertical_span_m"],
        "free_flight_volume_m3": flight["flight_space"]["free_flight_volume_m3"],
        "connected_height_band_count": flight["flight_space"]["connected_height_band_count"],
        "vertical_opportunity_fraction": vertical["vertical_opportunity_fraction"],
        "fixed_altitude_control_run": counterfactual["run"],
        "fixed_altitude_control_delta": counterfactual["free_minus_fixed_auc_delta"],
        "aerial_view_count": depth["aerial_view_count"],
        "mesh_collision_consistent": depth["mesh_collision_consistent"],
        "collision_replay_passed": replay["passed"],
        "invalid_depth_fraction": depth["invalid_depth_fraction"],
        "mesh_hole_fraction": mesh_hole_fraction,
    }


def _p04_episode(*, p03_row: dict[str, Any], admission: dict[str, Any]) -> dict[str, Any]:
    opportunity = admission["target_opportunity"]
    return {
        "episode_id": f"opportunity-{p03_row['scene_id']}-seed-{admission['target_seed']}",
        "scene_id": p03_row["scene_id"],
        "source_geometry_sha256": p03_row["source_geometry_sha256"],
        "flight_space_manifest_hash": p03_row["flight_space_manifest_hash"],
        "targets_total": opportunity["targets_total"],
        "observable_targets": opportunity["observable_targets"],
        "opportunities_total": opportunity["opportunities_total"],
        "zero_opportunity_targets": opportunity["zero_opportunity_targets"],
        "source_observation_ids_total": opportunity["source_observation_ids_total"],
        "reachable": opportunity["reachable"],
        "range": opportunity["range"],
        "fov": opportunity["fov"],
        "los": opportunity["los"],
        "surface_orientation": opportunity["surface_orientation"],
        "dwell": opportunity["dwell"],
        "source_observation_binding": opportunity["source_observation_binding"],
        "method_private_truth_fields": admission["method_private_truth_fields"],
    }


def main() -> int:
    args = parse_args()
    paths = {name: getattr(args, name).expanduser().resolve() for name in vars(args) if name not in {"evidence_root"}}
    for name, path in paths.items():
        if name.endswith("output"):
            continue
        if not path.is_file():
            raise FileNotFoundError(f"{name}: {path}")
    protocol = load_preflight_protocol(paths["protocol"])
    if protocol.schema_version != PREFLIGHT_PROTOCOL_SCHEMA_VERSION:
        raise ValueError("unexpected preflight protocol schema")
    p01 = _read(paths["p01"])
    p02 = _read(paths["p02"])
    if p01.get("phase_id") != "P01" or p02.get("phase_id") != "P02":
        raise ValueError("P01/P02 artifact identity mismatch")
    p01_payload = p01.get("payload", {})
    scenes = p01_payload.get("scenes")
    if not isinstance(scenes, list) or len(scenes) < 3:
        raise ValueError("P01 scene lock is incomplete")
    locked = {row["scene_id"]: row for row in scenes}
    if len(locked) != len(scenes):
        raise ValueError("P01 contains duplicate scene IDs")
    admissions = [_read(paths["train_admission"]), _read(paths["validation_admission"])]
    flights = [_read(paths["train_flight_space"]), _read(paths["validation_flight_space"])]
    depths = [_read(paths["train_depth"]), _read(paths["validation_depth"])]
    replays = [_read(paths["train_collision_replay"]), _read(paths["validation_collision_replay"])]
    p03_rows = [
        _scene_row(locked=locked, admission=admission, flight=flight, depth=depth, replay=replay)
        for admission, flight, depth, replay in zip(admissions, flights, depths, replays, strict=True)
    ]
    p03_rows.sort(key=lambda row: row["scene_id"])
    splits = {locked[row["scene_id"]]["split"] for row in p03_rows}
    if splits != {"train", "validation"}:
        raise ValueError("cohort must contain exactly one train and one validation scene")
    generator_hashes = {row.get("target_generator_sha256") for row in admissions}
    if len(generator_hashes) != 1 or not isinstance(next(iter(generator_hashes)), str):
        raise ValueError("cohort target generator hashes do not match")
    command_hash = canonical_sha256(
        sorted(row["runtime_command_sha256"] for row in admissions)
    )
    p03_payload = {
        "evidence_class": "real_runtime_measurement",
        "runtime_run_id": "isaac-hm3d-stratified-cohort-admission-vfov90-20260801",
        "runtime_command_sha256": command_hash,
        "navmesh_authorizes_flight": False,
        "admission_scope": "stratified_development_cohort",
        "scenes": p03_rows,
    }
    assignments = [
        {"scene_id": row["scene_id"], "split": row["split"], "asset_sha256": row["sha256"]}
        for row in sorted(scenes, key=lambda row: row["scene_id"])
    ]
    split_hash = canonical_sha256(assignments)
    p04_payload = {
        "evidence_class": "real_runtime_measurement",
        "runtime_run_id": "isaac-hm3d-target-opportunity-cohort-vfov90-20260801",
        "runtime_command_sha256": command_hash,
        "target_generator_sha256": next(iter(generator_hashes)),
        "split_manifest_sha256": split_hash,
        "episodes": [_p04_episode(p03_row=row, admission=next(admission for admission in admissions if admission["scene_id"] == row["scene_id"])) for row in p03_rows],
    }
    target_seed_manifest = {
        "generator_version": "hm3d-evaluator-target-opportunity-admission-v1",
        "seed_by_scene": {row["scene_id"]: admission["target_seed"] for row, admission in zip(p03_rows, sorted(admissions, key=lambda row: row["scene_id"]), strict=True)},
        "target_count": p04_payload["episodes"][0]["targets_total"],
    }
    difficulty_distribution = {
        "target_family": admissions[0]["target_family"],
        "public_sensor_contract": admissions[0]["public_sensor_contract"],
        "route_generation": admissions[0]["public_route_contract"]["route_generation"],
        "fixed_altitude_selection": admissions[0]["public_route_contract"]["fixed_altitude_selection"],
        "height_balancing": "geometric-height-tertiles-after-full-contract-validation",
    }
    p05_payload = {
        "evidence_class": "source_license_audit",
        "official_split_provenance": "hm3d-v0.2-official-asset-layout-locked-by-P01-no-test-development-access-v1",
        "dataset_version": p01_payload["dataset_version"],
        "scene_assignments": assignments,
        "split_manifest_sha256": split_hash,
        "target_generator_sha256": next(iter(generator_hashes)),
        "target_seed_manifest_sha256": canonical_sha256(target_seed_manifest),
        "difficulty_distribution_sha256": canonical_sha256(difficulty_distribution),
        "run_partition": "development",
        "test_used_for_development": False,
        "test_access_count_before_freeze": 0,
    }
    p03_hash = _write_new(paths["p03_output"], _envelope(phase="P03", kind="flight_space_3d", origin="real_runtime", payload=p03_payload))
    p04_hash = _write_new(paths["p04_output"], _envelope(phase="P04", kind="target_opportunity_closure", origin="real_runtime", payload=p04_payload))
    p05_hash = _write_new(paths["p05_output"], _envelope(phase="P05", kind="scene_split_freeze", origin="source_license_audit", payload=p05_payload))
    artifact_rows = [
        _artifact_ref(paths["p01"], phase="P01", kind="asset_lock", origin="source_license_audit"),
        _artifact_ref(paths["p02"], phase="P02", kind="runtime_aba_reset", origin="real_runtime"),
        {"phase_id": "P03", "kind": "flight_space_3d", "origin": "real_runtime", "path": str(paths["p03_output"]), "sha256": p03_hash},
        {"phase_id": "P04", "kind": "target_opportunity_closure", "origin": "real_runtime", "path": str(paths["p04_output"]), "sha256": p04_hash},
        {"phase_id": "P05", "kind": "scene_split_freeze", "origin": "source_license_audit", "path": str(paths["p05_output"]), "sha256": p05_hash},
    ]
    evidence_payload = {
        "schema_version": PREFLIGHT_EVIDENCE_SCHEMA_VERSION,
        "protocol_hash": protocol.protocol_hash,
        "requested_gate": "formal_experiment_start",
        "method_core": METHOD_CORE,
        "aerocity_bench_accesses": [],
        "artifacts": artifact_rows,
    }
    _write_new(paths["evidence_output"], evidence_payload)
    print(json.dumps({"status": "P03_P04_P05_ASSEMBLED", "p03": str(paths["p03_output"]), "p04": str(paths["p04_output"]), "p05": str(paths["p05_output"]), "evidence": str(paths["evidence_output"]), "protocol_hash": protocol.protocol_hash}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
