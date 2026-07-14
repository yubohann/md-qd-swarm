"""Read-only CPU provenance audit for T32 public_hard_box_06.

This audit is intentionally independent from the target generator, support
builder, machine contract, and C2b execution code.  It binds the recorded
public morphology box for Prop__extrusion_soundwall_01 to the composed USD
source, its authored collision-schema evidence, the public formal volume, and
the saved trajectory proxy artifacts.

The tool never launches Isaac Sim, PhysX, or a contact query.  Consequently,
it can establish static authored-schema provenance and recorded-artifact roles,
but it cannot establish runtime contact physics.  A missing static collision
schema is not proof that another runtime layer could never add collision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import site
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_t32_public_hard_box06_usd_collision_provenance_audit_v1"
GATE_SCHEMA = "md_qd_swarm_t32_public_hard_box06_collision_provenance_gate_v1"
TARGET_HARD_BOX_ID = "public_hard_box_06"
TARGET_PATH = (
    "/World/City/Rivermark/main/props/Prop__extrusion_soundwall_01Node/"
    "Prop__extrusion_soundwall_01"
)
TARGET_PATH_TAIL = "Prop__extrusion_soundwall_01"

DEFAULT_SUPPORT_ARTIFACT = (
    ROOT
    / "paper_notes"
    / "t32_sarenv_public_morphology_support_20260711"
    / "g0_g1_innerdev_public_morphology_support.json"
)
DEFAULT_GEOMETRY_ARTIFACT = (
    ROOT
    / "paper_notes"
    / "opening_aware_city_geometry_20260704_seed0108_liveartifact_v2"
    / "opening_aware_route_graph_costs.json"
)
DEFAULT_GEOMETRY_CONTRACT = DEFAULT_GEOMETRY_ARTIFACT.with_name("geometry_contract.json")
DEFAULT_STRUCTURAL_ARCHIVE = DEFAULT_GEOMETRY_ARTIFACT.with_name("structural_collision_boxes.json")
DEFAULT_PUBLIC_MANIFEST = (
    ROOT
    / "paper_notes"
    / "s4_s5_e10_target_density_T32_g0_generator_neutral_base_behavior_pressure_v4_train_innerdev_c2b_20260711_g0_openingaware_route_los"
    / "T32_seed2026079252"
    / "target_density_T32_seed2026079252_public_manifest.json"
)
DEFAULT_SCENE_USD = (
    ROOT
    / "isaaclab_high_fidelity_scenes"
    / "hi_fi_search_rescue_rivermark_city"
    / "hi_fi_search_rescue_rivermark_city.usda"
)
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "t32_public_hard_box06_usd_collision_provenance_audit_20260711"

_DLL_DIRECTORY_HANDLES: list[Any] = []
_COLLISION_SCHEMA_MARKERS = ("collisionapi", "collision")


def _root_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def _finite_vector(raw: Any, *, field: str, size: int) -> list[float]:
    if not isinstance(raw, list) or len(raw) != size:
        raise ValueError(f"{field} must contain exactly {size} numeric values")
    values = [float(value) for value in raw]
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{field} must be finite")
    return values


def _validate_box(raw: Any, *, field: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{field} must be an object")
    minimum = _finite_vector(raw.get("min"), field=f"{field}.min", size=3)
    maximum = _finite_vector(raw.get("max"), field=f"{field}.max", size=3)
    if any(lower >= upper for lower, upper in zip(minimum, maximum, strict=True)):
        raise ValueError(f"{field} has invalid AABB bounds")
    return {**raw, "min": minimum, "max": maximum}


def _volume_to_box(volume: list[float]) -> dict[str, list[float]]:
    values = _finite_vector(volume, field="formal_scoring_volume_m", size=6)
    box = {"min": [values[0], values[2], values[4]], "max": [values[1], values[3], values[5]]}
    if any(lower >= upper for lower, upper in zip(box["min"], box["max"], strict=True)):
        raise ValueError("formal_scoring_volume_m has invalid bounds")
    return box


def _box_size(box: dict[str, Any]) -> list[float]:
    return [float(upper) - float(lower) for lower, upper in zip(box["min"], box["max"], strict=True)]


def _box_volume(box: dict[str, Any]) -> float:
    return math.prod(_box_size(box))


def _clip_box(box: dict[str, Any], volume: dict[str, list[float]]) -> dict[str, list[float]] | None:
    minimum = [max(left, right) for left, right in zip(box["min"], volume["min"], strict=True)]
    maximum = [min(left, right) for left, right in zip(box["max"], volume["max"], strict=True)]
    if any(lower >= upper for lower, upper in zip(minimum, maximum, strict=True)):
        return None
    return {"min": minimum, "max": maximum}


def _boxes_match(left: dict[str, Any], right: dict[str, Any], *, tolerance: float = 1.0e-6) -> bool:
    return all(
        abs(float(a) - float(b)) <= tolerance
        for key in ("min", "max")
        for a, b in zip(left[key], right[key], strict=True)
    )


def _token_items(raw: Any) -> list[str]:
    if raw is None:
        return []
    for method_name in (
        "GetAddedOrExplicitItems",
        "GetExplicitItems",
        "GetAddedItems",
        "GetPrependedItems",
        "GetAppendedItems",
    ):
        method = getattr(raw, method_name, None)
        if callable(method):
            try:
                return sorted({str(item) for item in method()})
            except Exception:
                continue
    if isinstance(raw, (list, tuple, set)):
        return sorted({str(item) for item in raw})
    return [str(raw)]


def _collision_like_schema_names(names: list[str]) -> list[str]:
    return sorted(
        {
            str(name)
            for name in names
            if any(marker in str(name).lower() for marker in _COLLISION_SCHEMA_MARKERS)
        }
    )


def _candidate_pxr_roots() -> list[Path]:
    candidates: list[Path] = []
    for raw in os.environ.get("USD_PXR_ROOT", "").split(os.pathsep):
        if raw:
            candidates.append(Path(raw))

    site_roots: list[Path] = []
    try:
        site_roots.extend(Path(value) for value in site.getsitepackages())
    except Exception:
        pass
    try:
        site_roots.append(Path(site.getusersitepackages()))
    except Exception:
        pass
    site_roots.append(Path(sys.prefix) / "Lib" / "site-packages")

    for site_root in site_roots:
        cache_root = site_root / "isaacsim" / "extscache"
        if cache_root.is_dir():
            candidates.extend(sorted(cache_root.glob("omni.usd.libs-*")))

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        key = str(resolved).lower()
        if key not in seen and (resolved / "pxr" / "Usd").is_dir():
            unique.append(resolved)
            seen.add(key)
    return unique


def _import_pxr() -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    """Import USD bindings without launching Kit, simulation, or rendering."""

    try:
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics  # type: ignore[import-not-found]

        return Sdf, Usd, UsdGeom, UsdPhysics, {"bootstrap": "already_importable", "usd_library_root": None}
    except ImportError as first_error:
        import_error = first_error

    roots = _candidate_pxr_roots()
    for root in roots:
        root_text = str(root)
        if root_text not in sys.path:
            sys.path.insert(0, root_text)
        bin_dir = root / "bin"
        if bin_dir.is_dir() and hasattr(os, "add_dll_directory"):
            _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(str(bin_dir)))
        try:
            from pxr import Sdf, Usd, UsdGeom, UsdPhysics  # type: ignore[import-not-found]

            return Sdf, Usd, UsdGeom, UsdPhysics, {
                "bootstrap": "isaacsim_extscache_cpu_usd_bindings",
                "usd_library_root": str(root),
            }
        except ImportError as current_error:
            import_error = current_error
            sys.modules.pop("pxr", None)

    raise RuntimeError(
        "USD Python bindings are unavailable. Run this read-only audit with the Isaac Lab Python environment "
        "or set USD_PXR_ROOT to an omni.usd.libs extension root."
    ) from import_error


def _parse_scene_reference(scene_path: Path) -> dict[str, Any]:
    text = scene_path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"(?:prepend\s+)?references\s*=\s*@([^@]+rivermark\.usd)@", text, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"could not find a Rivermark USD reference in {scene_path}")
    referenced_path = Path(match.group(1))
    return {
        "scene_wrapper_path": _rel(scene_path),
        "scene_wrapper_sha256": _sha256(scene_path),
        "referenced_rivermark_root_path": _rel(referenced_path),
        "referenced_rivermark_root_exists": referenced_path.is_file(),
        "referenced_rivermark_root_sha256": _sha256(referenced_path) if referenced_path.is_file() else None,
    }


def _usd_static_evidence(scene_path: Path) -> dict[str, Any]:
    Sdf, Usd, UsdGeom, UsdPhysics, runtime = _import_pxr()

    # Load only the referenced city branch after the wrapper is parsed. This is
    # composition-only CPU work; it does not instantiate a PhysX scene.
    stage = Usd.Stage.Open(str(scene_path), Usd.Stage.LoadNone)
    if stage is None:
        raise RuntimeError(f"could not open USD stage: {scene_path}")
    stage.Load("/World/City/Rivermark")
    target = stage.GetPrimAtPath(TARGET_PATH)
    if not target or not target.IsValid():
        raise ValueError(f"target prim does not resolve in composed stage: {TARGET_PATH}")

    applied_schemas = sorted(str(name) for name in target.GetAppliedSchemas())
    target_has_collision_api = bool(target.HasAPI(UsdPhysics.CollisionAPI))
    target_collision_attributes = sorted(
        attribute.GetName()
        for attribute in target.GetAttributes()
        if any(marker in attribute.GetName().lower() for marker in ("collision", "physx", "physics:"))
    )

    ancestor_rows: list[dict[str, Any]] = []
    current = target
    while current and current.IsValid():
        schemas = sorted(str(name) for name in current.GetAppliedSchemas())
        ancestor_rows.append(
            {
                "path": str(current.GetPath()),
                "type_name": str(current.GetTypeName()),
                "applied_schemas": schemas,
                "has_usd_physics_collision_api": bool(current.HasAPI(UsdPhysics.CollisionAPI)),
                "collision_like_applied_schemas": _collision_like_schema_names(schemas),
            }
        )
        current = current.GetParent()

    descendant_rows: list[dict[str, Any]] = []
    for prim in Usd.PrimRange(target):
        schemas = sorted(str(name) for name in prim.GetAppliedSchemas())
        has_collision = bool(prim.HasAPI(UsdPhysics.CollisionAPI))
        collision_like = _collision_like_schema_names(schemas)
        if has_collision or collision_like:
            descendant_rows.append(
                {
                    "path": str(prim.GetPath()),
                    "type_name": str(prim.GetTypeName()),
                    "applied_schemas": schemas,
                    "has_usd_physics_collision_api": has_collision,
                    "collision_like_applied_schemas": collision_like,
                }
            )

    mesh = UsdGeom.Mesh(target)
    is_mesh = bool(mesh)
    mesh_summary: dict[str, Any] = {"is_usd_geom_mesh": is_mesh}
    if is_mesh:
        mesh_summary.update(
            {
                "point_count": len(mesh.GetPointsAttr().Get() or []),
                "face_count": len(mesh.GetFaceVertexCountsAttr().Get() or []),
                "face_vertex_index_count": len(mesh.GetFaceVertexIndicesAttr().Get() or []),
            }
        )

    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    world_range = bbox_cache.ComputeWorldBound(target).ComputeAlignedRange()
    world_box = {
        "min": [float(value) for value in world_range.GetMin()],
        "max": [float(value) for value in world_range.GetMax()],
    }

    source_specs = list(target.GetPrimStack())
    if not source_specs:
        raise RuntimeError("target prim has no composed prim stack")
    source_rows: list[dict[str, Any]] = []
    for spec in source_specs:
        source_layer_path = Path(spec.layer.identifier)
        source_rows.append(
            {
                "layer_identifier": str(spec.layer.identifier),
                "layer_path": _rel(source_layer_path),
                "layer_exists": source_layer_path.is_file(),
                "layer_sha256": _sha256(source_layer_path) if source_layer_path.is_file() else None,
                "prim_path_in_layer": str(spec.path),
                "type_name": str(spec.typeName),
                "authored_api_schemas": _token_items(spec.GetInfo("apiSchemas")),
            }
        )

    source_collision_schemas = sorted(
        {
            schema
            for row in source_rows
            for schema in _collision_like_schema_names(list(row["authored_api_schemas"]))
        }
    )
    static_collision_schema_present = bool(
        target_has_collision_api
        or source_collision_schemas
        or any(row["has_usd_physics_collision_api"] for row in ancestor_rows)
        or descendant_rows
    )
    return {
        "inspection_mode": "composed_usd_static_schema_and_mesh_cpu_only",
        "runtime": {
            **runtime,
            "isaac_sim_or_kit_launched": False,
            "physx_simulation_started": False,
            "runtime_contact_query_performed": False,
        },
        "target_path": TARGET_PATH,
        "target_prim_resolves": True,
        "target_prim": {
            "type_name": str(target.GetTypeName()),
            "is_active": bool(target.IsActive()),
            "is_defined": bool(target.IsDefined()),
            "is_instance": bool(target.IsInstance()),
            "applied_schemas": applied_schemas,
            "collision_like_applied_schemas": _collision_like_schema_names(applied_schemas),
            "has_usd_physics_collision_api": target_has_collision_api,
            "collision_or_physx_attribute_names": target_collision_attributes,
            "mesh": mesh_summary,
            "world_aabb_m": world_box,
        },
        "ancestor_static_schema_rows": ancestor_rows,
        "collision_schema_descendant_rows": descendant_rows,
        "source_prim_stack": source_rows,
        "source_authored_collision_like_schemas": source_collision_schemas,
        "static_collision_schema_evidence_present": static_collision_schema_present,
        "static_collision_schema_interpretation": (
            "No collision schema evidence is equivalent to no authored collision evidence in this composed USD "
            "snapshot. It is not proof that a separate runtime session layer or a live PhysX setup can never add it."
        ),
    }


def _find_target_box(boxes: list[Any], *, field: str) -> tuple[int, dict[str, Any]]:
    matches: list[tuple[int, dict[str, Any]]] = []
    for index, raw in enumerate(boxes):
        if not isinstance(raw, dict):
            continue
        if str(raw.get("path") or "") == TARGET_PATH:
            matches.append((index, _validate_box(raw, field=f"{field}[{index}]")))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {TARGET_PATH_TAIL} entry in {field}, found {len(matches)}")
    return matches[0]


def _path_member(rows: Any, target_path: str) -> bool:
    return any(isinstance(row, dict) and str(row.get("path") or "") == target_path for row in rows or [])


def _target_path_in_event_samples(rows: Any, target_path: str) -> bool:
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        for hit in row.get("hits_first") or []:
            if isinstance(hit, dict) and str(hit.get("path") or "") == target_path:
                return True
    return False


def _recorded_artifact_evidence(
    *,
    support_path: Path,
    geometry_path: Path,
    geometry_contract_path: Path,
    structural_archive_path: Path,
    public_manifest_path: Path,
) -> dict[str, Any]:
    support = _read_json(support_path)
    geometry = _read_json(geometry_path)
    geometry_contract = _read_json(geometry_contract_path)
    structural_archive = _read_json(structural_archive_path)
    public_manifest = _read_json(public_manifest_path)

    public_volume = _finite_vector(
        public_manifest.get("formal_scoring_volume_m"), field="public_manifest.formal_scoring_volume_m", size=6
    )
    contract_volume = _finite_vector(
        geometry_contract.get("formal_scoring_volume_m"), field="geometry_contract.formal_scoring_volume_m", size=6
    )
    geometry_boxes = geometry.get("hard_block_boxes")
    if not isinstance(geometry_boxes, list):
        raise ValueError("geometry hard_block_boxes must be a list")
    geometry_index, geometry_box = _find_target_box(geometry_boxes, field="geometry.hard_block_boxes")
    if geometry_index != int(TARGET_HARD_BOX_ID.rsplit("_", 1)[1]):
        raise ValueError(f"{TARGET_HARD_BOX_ID} no longer maps to the expected geometry hard-box index")

    summary = support.get("surface_summary") if isinstance(support.get("surface_summary"), dict) else {}
    diagnostics = summary.get("hard_box_proximity_diagnostics") or []
    diagnostic_matches = [
        row
        for row in diagnostics
        if isinstance(row, dict) and str(row.get("public_hard_box_id") or "") == TARGET_HARD_BOX_ID
    ]
    if len(diagnostic_matches) != 1:
        raise ValueError(f"support artifact must contain exactly one {TARGET_HARD_BOX_ID} diagnostic")
    support_diagnostic = diagnostic_matches[0]
    if str(support_diagnostic.get("path_tail") or "") != TARGET_PATH_TAIL:
        raise ValueError("support hard-box diagnostic no longer names the expected soundwall")

    source_geometry_raw = str(geometry_contract.get("source_geometry_artifact") or "")
    if not source_geometry_raw:
        raise ValueError("geometry contract lacks source_geometry_artifact")
    trajectory_artifact_path = _root_path(source_geometry_raw)
    trajectory_artifact = _read_json(trajectory_artifact_path)

    structural_rows = trajectory_artifact.get("structural_boxes_first") or []
    trajectory_contract = (
        (geometry_contract.get("geometry_contract") or {}).get("trajectory_collision")
        if isinstance(geometry_contract.get("geometry_contract"), dict)
        else {}
    )
    if not isinstance(trajectory_contract, dict):
        trajectory_contract = {}
    source_gate = str(trajectory_contract.get("source") or "")
    final_proxy_member = _path_member(structural_rows, TARGET_PATH)
    if source_gate != "full_city_motion_boxes_v1":
        raise ValueError("geometry contract no longer identifies full_city_motion_boxes_v1 as the final trajectory gate")

    archive_member = _path_member(structural_archive.get("boxes") or [], TARGET_PATH)
    public_volume_box = _volume_to_box(public_volume)
    clipped_box = _clip_box(geometry_box, public_volume_box)
    if clipped_box is None:
        raise ValueError("recorded soundwall AABB no longer intersects the public formal volume")

    all_visual_sample_has_target = _target_path_in_event_samples(
        trajectory_artifact.get("all_visual_events_first"), TARGET_PATH
    )
    blocking_sample_has_target = _target_path_in_event_samples(
        trajectory_artifact.get("blocking_events_first"), TARGET_PATH
    )
    return {
        "input_bindings": {
            "public_morphology_support": {"path": _rel(support_path), "sha256": _sha256(support_path)},
            "geometry_artifact": {"path": _rel(geometry_path), "sha256": _sha256(geometry_path)},
            "geometry_contract": {"path": _rel(geometry_contract_path), "sha256": _sha256(geometry_contract_path)},
            "structural_hard_box_archive": {
                "path": _rel(structural_archive_path),
                "sha256": _sha256(structural_archive_path),
            },
            "public_manifest": {"path": _rel(public_manifest_path), "sha256": _sha256(public_manifest_path)},
            "trajectory_reaudit_artifact": {
                "path": _rel(trajectory_artifact_path),
                "sha256": _sha256(trajectory_artifact_path),
            },
        },
        "formal_volume": {
            "public_manifest_formal_scoring_volume_m": public_volume,
            "geometry_contract_formal_scoring_volume_m": contract_volume,
            "public_manifest_and_contract_match": all(
                abs(left - right) <= 1.0e-9 for left, right in zip(public_volume, contract_volume, strict=True)
            ),
            "soundwall_recorded_full_aabb_m": {"min": geometry_box["min"], "max": geometry_box["max"]},
            "soundwall_clipped_to_formal_volume_aabb_m": clipped_box,
            "soundwall_full_aabb_volume_m3": _box_volume(geometry_box),
            "soundwall_clipped_aabb_volume_m3": _box_volume(clipped_box),
            "soundwall_clipped_to_full_aabb_volume_fraction": _box_volume(clipped_box) / _box_volume(geometry_box),
        },
        "recorded_public_morphology_support": {
            "member": True,
            "public_hard_box_id": TARGET_HARD_BOX_ID,
            "hard_box_index": geometry_index,
            "geometry_class": geometry_box.get("geometry_class"),
            "classification_reason": geometry_box.get("classification_reason"),
            "source": geometry_box.get("source"),
            "source_layer": geometry_box.get("source_layer"),
            "recorded_nearest_candidate_count": support_diagnostic.get("nearest_candidate_count"),
            "recorded_nearest_within_hard_adjacency_count": support_diagnostic.get(
                "nearest_within_hard_adjacency_count"
            ),
            "recorded_hard_adjacency_m": summary.get("hard_adjacency_m"),
            "recorded_geometry_is_visual_layer": str(geometry_box.get("source_layer") or "").endswith(":visual"),
        },
        "recorded_geometry_artifacts": {
            "visual_boxes_member": _path_member(trajectory_artifact.get("visual_boxes"), TARGET_PATH),
            "visual_blocking_boxes_member": _path_member(trajectory_artifact.get("blocking_boxes"), TARGET_PATH),
            "opening_candidate_boxes_member": _path_member(
                trajectory_artifact.get("opening_candidate_boxes"), TARGET_PATH
            ),
            "saved_structural_hard_box_archive_member": archive_member,
            "final_trajectory_proxy_member": final_proxy_member,
            "final_trajectory_proxy_field": "structural_boxes_first",
            "final_trajectory_proxy_box_count": len(structural_rows),
            "final_trajectory_proxy_source": source_gate,
            "final_trajectory_rule": trajectory_contract.get("rule"),
            "full_city_motion_max_box_extent_m": (
                (geometry_contract.get("full_city_motion_summary") or {}).get("max_box_extent_m")
            ),
            "soundwall_max_box_extent_m": max(_box_size(geometry_box)),
            "all_visual_event_samples_contain_target_path": all_visual_sample_has_target,
            "blocking_event_samples_contain_target_path": blocking_sample_has_target,
            "recording_limit": (
                "The *_events_first arrays are samples, not a complete PhysX contact log; absence from them is not "
                "evidence of no runtime contact."
            ),
        },
        "runtime_contact_evidence": {
            "physx_contact_trace_present": False,
            "physx_contact_query_performed_by_this_audit": False,
            "recorded_event_samples_are_contact_proof": False,
            "conclusion": (
                "No contact-physics conclusion is available from the inspected static USD and AABB artifacts."
            ),
        },
    }


def _role_decision(
    *,
    static_collision_schema_evidence: bool,
    target_is_mesh: bool,
    recorded_morphology_member: bool,
    recorded_trajectory_member: bool,
) -> dict[str, Any]:
    """Return an eligibility decision, never a claim about runtime contact."""

    collision_grounded_eligibility = bool(static_collision_schema_evidence and target_is_mesh)
    if not collision_grounded_eligibility:
        public_morphology = "exclude_from_collision_grounded_public_morphology_support"
        trajectory = "exclude_from_trajectory_collision_proxy"
        overall = "neither"
    else:
        public_morphology = (
            "include_in_collision_grounded_public_morphology_support"
            if recorded_morphology_member
            else "exclude_from_collision_grounded_public_morphology_support"
        )
        trajectory = (
            "include_in_trajectory_collision_proxy"
            if recorded_trajectory_member
            else "exclude_from_trajectory_collision_proxy"
        )
        if recorded_morphology_member and recorded_trajectory_member:
            overall = "both"
        elif recorded_morphology_member:
            overall = "public_morphology_support_only"
        elif recorded_trajectory_member:
            overall = "trajectory_collision_proxy_only"
        else:
            overall = "neither"
    return {
        "semantic_scope": "collision-grounded roles only; visual-only descriptive geometry is not promoted by this audit",
        "static_collision_schema_evidence": static_collision_schema_evidence,
        "target_is_mesh": target_is_mesh,
        "collision_grounded_eligibility": collision_grounded_eligibility,
        "recorded_state": {
            "public_morphology_support_member": recorded_morphology_member,
            "final_trajectory_collision_proxy_member": recorded_trajectory_member,
        },
        "recommended_public_morphology_support_role": public_morphology,
        "recommended_trajectory_collision_proxy_role": trajectory,
        "recommended_combined_role": overall,
        "runtime_contact_physics_claim": "not_inferred",
        "interpretation": (
            "Static schema evidence can establish eligibility for a collision-grounded role but cannot establish an "
            "actual runtime contact. Without that schema evidence, this audit recommends neither role while leaving "
            "any artifact migration to a separately reviewed change."
        ),
    }


def _self_test() -> dict[str, bool]:
    volume = _volume_to_box([0.0, 10.0, 0.0, 10.0, 0.0, 10.0])
    clipped = _clip_box({"min": [-1.0, 2.0, 2.0], "max": [3.0, 8.0, 8.0]}, volume)
    no_overlap = _clip_box({"min": [11.0, 0.0, 0.0], "max": [12.0, 1.0, 1.0]}, volume)
    neither = _role_decision(
        static_collision_schema_evidence=False,
        target_is_mesh=True,
        recorded_morphology_member=True,
        recorded_trajectory_member=False,
    )
    morphology_only = _role_decision(
        static_collision_schema_evidence=True,
        target_is_mesh=True,
        recorded_morphology_member=True,
        recorded_trajectory_member=False,
    )
    both = _role_decision(
        static_collision_schema_evidence=True,
        target_is_mesh=True,
        recorded_morphology_member=True,
        recorded_trajectory_member=True,
    )
    return {
        "clip_intersection_is_correct": clipped == {"min": [0.0, 2.0, 2.0], "max": [3.0, 8.0, 8.0]},
        "disjoint_boxes_do_not_intersect": no_overlap is None,
        "missing_static_schema_forces_neither": neither["recommended_combined_role"] == "neither",
        "static_schema_preserves_morphology_only_decision": morphology_only["recommended_combined_role"]
        == "public_morphology_support_only",
        "static_schema_preserves_both_decision": both["recommended_combined_role"] == "both",
        "all_decisions_refuse_contact_claim": all(
            row["runtime_contact_physics_claim"] == "not_inferred" for row in (neither, morphology_only, both)
        ),
    }


def _build_report(
    *,
    support_path: Path,
    geometry_path: Path,
    geometry_contract_path: Path,
    structural_archive_path: Path,
    public_manifest_path: Path,
    scene_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    for path in (
        support_path,
        geometry_path,
        geometry_contract_path,
        structural_archive_path,
        public_manifest_path,
        scene_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    scene_reference = _parse_scene_reference(scene_path)
    recorded = _recorded_artifact_evidence(
        support_path=support_path,
        geometry_path=geometry_path,
        geometry_contract_path=geometry_contract_path,
        structural_archive_path=structural_archive_path,
        public_manifest_path=public_manifest_path,
    )
    usd = _usd_static_evidence(scene_path)
    recorded_box = recorded["formal_volume"]["soundwall_recorded_full_aabb_m"]
    usd_box = usd["target_prim"]["world_aabb_m"]
    usd_recorded_aabb_match = _boxes_match(recorded_box, usd_box)
    decision = _role_decision(
        static_collision_schema_evidence=bool(usd["static_collision_schema_evidence_present"]),
        target_is_mesh=bool((usd["target_prim"]["mesh"] or {}).get("is_usd_geom_mesh")),
        recorded_morphology_member=bool(recorded["recorded_public_morphology_support"]["member"]),
        recorded_trajectory_member=bool(recorded["recorded_geometry_artifacts"]["final_trajectory_proxy_member"]),
    )
    checks = {
        "scene_wrapper_references_existing_rivermark_root": bool(scene_reference["referenced_rivermark_root_exists"]),
        "composed_target_prim_resolves": bool(usd["target_prim_resolves"]),
        "target_path_tail_is_expected": TARGET_PATH.rsplit("/", 1)[-1] == TARGET_PATH_TAIL,
        "target_is_mesh": bool((usd["target_prim"]["mesh"] or {}).get("is_usd_geom_mesh")),
        "usd_world_aabb_matches_recorded_hard_box": usd_recorded_aabb_match,
        "public_and_geometry_contract_formal_volumes_match": bool(
            recorded["formal_volume"]["public_manifest_and_contract_match"]
        ),
        "recorded_public_morphology_support_identifies_public_hard_box_06": bool(
            recorded["recorded_public_morphology_support"]["member"]
        ),
        "recorded_final_trajectory_proxy_excludes_soundwall": not bool(
            recorded["recorded_geometry_artifacts"]["final_trajectory_proxy_member"]
        ),
        "static_usd_collision_schema_evidence_is_absent": not bool(usd["static_collision_schema_evidence_present"]),
        "collision_grounded_role_decision_is_neither": decision["recommended_combined_role"] == "neither",
        "runtime_contact_physics_not_inferred": decision["runtime_contact_physics_claim"] == "not_inferred",
        "audit_does_not_authorize_protected_mutations": True,
    }
    report = {
        "schema": SCHEMA,
        "artifact_role": "independent_read_only_cpu_usd_physx_collision_provenance_audit",
        "scope": {
            "target_hard_box_id": TARGET_HARD_BOX_ID,
            "target_prim_path": TARGET_PATH,
            "creates_targets": False,
            "changes_target_distribution": False,
            "changes_thresholds": False,
            "changes_generator": False,
            "changes_machine_contract": False,
            "changes_current_status": False,
            "changes_c2b_protected_files": False,
            "deletes_or_rewrites_historical_artifacts": False,
            "hidden_target_coordinates_read": False,
            "method_or_policy_outcomes_read": False,
        },
        "scene_reference": scene_reference,
        "recorded_artifact_evidence": recorded,
        "usd_static_schema_evidence": usd,
        "usd_recorded_aabb_match": {
            "matches_within_1e-6_m": usd_recorded_aabb_match,
            "usd_world_aabb_m": usd_box,
            "recorded_aabb_m": recorded_box,
        },
        "role_decision": decision,
        "checks": checks,
        "audit_valid": all(checks.values()),
        "falsifiable_limits": [
            "A future authored or composed PhysicsCollisionAPI/Physx collision schema on the target or its collision mesh would falsify the static-schema-absent finding for that exact USD binding.",
            "A future final trajectory proxy artifact containing the exact target path would falsify the recorded final-proxy-exclusion finding.",
            "A runtime PhysX contact trace or a contact query is required to establish an actual contact; this audit intentionally does neither.",
        ],
    }
    gate = {
        "schema": GATE_SCHEMA,
        "audit_schema": SCHEMA,
        "audit_valid": report["audit_valid"],
        "status": "pass_read_only_hold_no_collision_provenance"
        if report["audit_valid"]
        else "fail_provenance_binding_or_static_schema_check",
        "recommended_combined_role": decision["recommended_combined_role"],
        "recorded_combined_role": {
            "public_morphology_support": decision["recorded_state"]["public_morphology_support_member"],
            "final_trajectory_collision_proxy": decision["recorded_state"]["final_trajectory_collision_proxy_member"],
        },
        "runtime_contact_physics": "not_inferred",
        "mutation_authorization": {
            "generator": False,
            "thresholds": False,
            "target_distribution": False,
            "machine_contract": False,
            "CURRENT_STATUS": False,
            "C2b_protected_files": False,
        },
        "claim_authorization": {
            "hard_box06_as_collision_grounded_realism_evidence": False,
            "hard_box06_as_collision_grounded_geometry_pressure_evidence": False,
            "hard_box06_as_physical_contact_evidence": False,
        },
        "historical_artifact_handling": {
            "delete_historical_artifacts": False,
            "rewrite_historical_artifacts": False,
            "required_action": "preserve historical artifacts and bind any future migration as a new reviewed artifact",
        },
        "next_required_action": (
            "Keep the current artifacts frozen. Any change to public morphology support or the trajectory proxy requires a "
            "separate reviewed artifact migration with new provenance and, if a physical-contact claim is desired, a "
            "non-mutating runtime contact query or trace."
        ),
    }
    return report, gate


def _markdown(report: dict[str, Any], gate: dict[str, Any]) -> str:
    recorded = report["recorded_artifact_evidence"]
    usd = report["usd_static_schema_evidence"]
    decision = report["role_decision"]
    geometry = recorded["recorded_geometry_artifacts"]
    morphology = recorded["recorded_public_morphology_support"]
    lines = [
        "# public_hard_box_06 USD/PhysX Collision Provenance Audit",
        "",
        f"Gate: `{gate['status']}`",
        "",
        "| Evidence | Result |",
        "|---|---|",
        f"| Target USD prim | `{usd['target_path']}` |",
        f"| USD target type | `{usd['target_prim']['type_name']}` |",
        f"| USD PhysicsCollisionAPI authored | `{str(usd['target_prim']['has_usd_physics_collision_api']).lower()}` |",
        f"| Collision-like authored schemas | `{usd['source_authored_collision_like_schemas']}` |",
        f"| Recorded public morphology member | `{str(morphology['member']).lower()}` |",
        f"| Recorded final trajectory proxy member | `{str(geometry['final_trajectory_proxy_member']).lower()}` |",
        f"| USD/recorded AABB match | `{str(report['usd_recorded_aabb_match']['matches_within_1e-6_m']).lower()}` |",
        f"| Recommended collision-grounded role | `{decision['recommended_combined_role']}` |",
        "",
        "The composed source resolves to a mesh and matches the recorded AABB, but it does not author a USD collision "
        "schema on the target, its descendants, or its ancestor chain. The recorded morphology artifact includes the "
        "visual AABB as `public_hard_box_06`; the final `structural_boxes_first` trajectory proxy excludes it.",
        "",
        "This is a static-source and artifact-provenance result only. It does not infer that the mesh can never collide "
        "at runtime, and it does not infer any actual PhysX contact without a non-mutating runtime contact trace or query.",
        "",
        "No generator, threshold, target-distribution, machine-contract, CURRENT_STATUS, or C2b file is authorized to "
        "change from this audit. This hold gate also forbids using hard_box06 as collision-grounded realism, "
        "geometry-pressure, or physical-contact evidence; historical artifacts remain preserved rather than deleted.",
        "",
    ]
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--support-artifact", type=Path, default=DEFAULT_SUPPORT_ARTIFACT)
    parser.add_argument("--geometry-artifact", type=Path, default=DEFAULT_GEOMETRY_ARTIFACT)
    parser.add_argument("--geometry-contract", type=Path, default=DEFAULT_GEOMETRY_CONTRACT)
    parser.add_argument("--structural-collision-boxes", type=Path, default=DEFAULT_STRUCTURAL_ARCHIVE)
    parser.add_argument("--public-manifest", type=Path, default=DEFAULT_PUBLIC_MANIFEST)
    parser.add_argument("--scene-usd", type=Path, default=DEFAULT_SCENE_USD)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.self_test:
        checks = _self_test()
        print(json.dumps({"self_test": checks, "passed": all(checks.values())}, indent=2, sort_keys=True))
        return 0 if all(checks.values()) else 1

    report, gate = _build_report(
        support_path=_root_path(args.support_artifact),
        geometry_path=_root_path(args.geometry_artifact),
        geometry_contract_path=_root_path(args.geometry_contract),
        structural_archive_path=_root_path(args.structural_collision_boxes),
        public_manifest_path=_root_path(args.public_manifest),
        scene_path=_root_path(args.scene_usd),
    )
    output_dir = _root_path(args.output_dir)
    report_path = output_dir / "usd_physx_collision_provenance_audit.json"
    gate_path = output_dir / "collision_provenance_gate.json"
    markdown_path = output_dir / "usd_physx_collision_provenance_audit.md"
    _write_json(report_path, report)
    _write_json(gate_path, gate)
    markdown_path.write_text(_markdown(report, gate), encoding="utf-8")
    print(
        json.dumps(
            {
                "audit": _rel(report_path),
                "gate": _rel(gate_path),
                "gate_status": gate["status"],
                "recommended_combined_role": gate["recommended_combined_role"],
                "audit_valid": report["audit_valid"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["audit_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
