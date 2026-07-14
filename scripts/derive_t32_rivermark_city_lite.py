"""Construct and statically audit the explicit RIVERMARK_CITY_LITE_v1 USD.

This tool never starts SimulationApp.  It keeps the official road/building
composition that the task needs, replaces the all-props sublayer with explicit
references to structural instances only, and writes an immutable provenance
contract.  A later Isaac admission is still required for physics and sensors.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_t32_rivermark_city_lite_scene_contract_v1"
INVENTORY_SCHEMA = "md_qd_swarm_t32_rivermark_city_lite_inventory_v1"
SCENE_ID = "RIVERMARK_CITY_LITE_v1"
_DLL_HANDLES: list[Any] = []


class CityLiteError(ValueError):
    """Raised when City-Lite construction cannot prove its static boundary."""


def _resolve_isaac_python() -> Path:
    """Resolve one current IsaacSim Python without trusting the shell alias."""

    candidates: list[Path] = []
    override = os.environ.get("ISAACLAB_PYTHON", "").strip()
    if override:
        candidates.append(Path(override).expanduser())
    candidates.append(Path(sys.executable))
    conda_root = Path.home() / "anaconda3" / "envs"
    if conda_root.is_dir():
        candidates.extend(sorted(conda_root.glob("*/python.exe")))

    valid: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen or not candidate.is_file():
            continue
        seen.add(candidate)
        extcache = candidate.parent / "Lib" / "site-packages" / "isaacsim" / "extscache"
        if len(list(extcache.glob("omni.usd.libs-*.wx64.r.cp*"))) == 1:
            valid.append(candidate)
    if len(valid) != 1:
        raise CityLiteError(
            "cannot resolve exactly one IsaacSim Python for the no-app USD probe: "
            + ", ".join(str(path) for path in valid)
        )
    return valid[0]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CityLiteError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CityLiteError(f"expected a JSON object: {path}")
    return value


def _binding(
    path: Path, *, final_path: Path | None = None, preserve_path: bool = False
) -> dict[str, Any]:
    path = Path(os.path.abspath(path)) if preserve_path else path.resolve()
    if not path.is_file():
        raise CityLiteError(f"required file is missing: {path}")
    return {
        "path": str(Path(os.path.abspath(final_path or path)) if preserve_path else (final_path or path).resolve()),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
    }


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _reject_unsafe_path(path: Path, label: str, *, project_local: bool = False) -> Path:
    path = path.resolve()
    text = str(path).replace("/", "\\").lower()
    if path.drive.upper() == "F:" or any(token in text for token in ("validation64", "blind128")):
        raise CityLiteError(f"{label} uses a sealed or read-only path: {path}")
    if project_local and not path.is_relative_to(ROOT.resolve()):
        raise CityLiteError(f"{label} must be project-local: {path}")
    return path


def _bootstrap_pxr() -> tuple[Any, Any, Any, dict[str, Any]]:
    """Import OpenUSD from the current environment without starting Kit."""

    try:
        Usd = importlib.import_module("pxr.Usd")
        Sdf = importlib.import_module("pxr.Sdf")
        UsdUtils = importlib.import_module("pxr.UsdUtils")
        return Usd, Sdf, UsdUtils, {"source": "ambient_pxr", "simulation_app_started": False}
    except ModuleNotFoundError:
        pass

    site = _resolve_isaac_python().parent / "Lib" / "site-packages" / "isaacsim" / "extscache"
    matches = sorted(site.glob("omni.usd.libs-*.wx64.r.cp*"))
    if len(matches) != 1:
        raise CityLiteError(f"cannot resolve one no-app omni.usd.libs under {site}")
    usd_root = matches[0].resolve()
    bin_dir = usd_root / "bin"
    if os.name == "nt":
        _DLL_HANDLES.append(os.add_dll_directory(str(bin_dir)))
    sys.path.insert(0, str(usd_root))
    # Importing Usd/UsdUtils as well as Sdf registers the crate plugins used by
    # the mixed-version official package.
    Usd = importlib.import_module("pxr.Usd")
    Sdf = importlib.import_module("pxr.Sdf")
    UsdUtils = importlib.import_module("pxr.UsdUtils")
    return Usd, Sdf, UsdUtils, {
        "source": "isaacsim_extscache_no_app",
        "usd_root": str(usd_root),
        "usd_root_sha256": _canonical(str(usd_root)),
        "simulation_app_started": False,
    }


def _list_items(proxy: Any) -> list[Any]:
    output: list[Any] = []
    for name in ("explicitItems", "prependedItems", "appendedItems", "addedItems"):
        output.extend(list(getattr(proxy, name)))
    return output


def _walk_specs(prim: Any) -> Iterable[Any]:
    yield prim
    for child in prim.nameChildren.values():
        yield from _walk_specs(child)


def _references_in_subtree(prim: Any) -> list[str]:
    output: list[str] = []
    for spec in _walk_specs(prim):
        output.extend(str(item.assetPath) for item in _list_items(spec.referenceList) if item.assetPath)
        output.extend(str(item.assetPath) for item in _list_items(spec.payloadList) if item.assetPath)
    return output


def _resolve_payload_layer(source_city: Path, Sdf: Any) -> tuple[Path, Path, Any]:
    city_layer = Sdf.Layer.FindOrOpen(str(source_city))
    if city_layer is None:
        raise CityLiteError(f"cannot open official source root: {source_city}")
    main_spec = city_layer.GetPrimAtPath("/World/main")
    if main_spec is None:
        raise CityLiteError("official source has no /World/main payload")
    payloads = _list_items(main_spec.payloadList)
    if len(payloads) != 1 or not payloads[0].assetPath:
        raise CityLiteError("official source must have exactly one /World/main payload")
    raw_payload = Path(str(payloads[0].assetPath).replace("/", os.sep))
    main_path = Path(os.path.abspath(raw_payload if raw_payload.is_absolute() else source_city.parent / raw_payload))
    if not main_path.is_file():
        raise CityLiteError(f"official main payload is missing: {main_path}")
    main_layer = Sdf.Layer.FindOrOpen(str(main_path))
    if main_layer is None:
        raise CityLiteError(f"cannot open official main payload: {main_path}")
    return main_path, source_city, main_layer


def _validate_inventory(payload: dict[str, Any], main_layer: Any) -> dict[str, Any]:
    keep = [str(value) for value in payload.get("keep_sublayer_basenames") or []]
    remove = [str(value) for value in payload.get("remove_sublayer_basenames") or []]
    patterns = [str(value) for value in payload.get("keep_prop_reference_patterns") or []]
    required_tokens = [str(value).lower() for value in payload.get("required_removed_prop_tokens") or []]
    minimum_structures = int(payload.get("minimum_retained_structural_prop_instances", 0))
    source_basenames = [Path(str(value)).name for value in main_layer.subLayerPaths]
    checks = {
        "schema": payload.get("schema") == INVENTORY_SCHEMA,
        "scene_id": payload.get("scene_id") == SCENE_ID,
        "keep_remove_nonempty": bool(keep) and bool(remove),
        "keep_remove_disjoint": not set(keep).intersection(remove),
        "every_source_sublayer_classified": set(source_basenames) == set(keep).union(remove),
        "props_is_filtered_not_directly_kept": "sub_props.usd" in remove and "sub_props.usd" not in keep,
        "foliage_grass_removed": {"sub_foliage.usd", "sub_grass.usd", "sub_island_grass.usd"}.issubset(remove),
        "structural_prop_patterns_present": bool(patterns),
        "named_clutter_tokens_present": bool(required_tokens),
        "minimum_structural_instances_positive": minimum_structures > 0,
    }
    if not all(checks.values()):
        failed = [name for name, value in checks.items() if not value]
        raise CityLiteError("inventory classification failed: " + ", ".join(failed))
    return {
        "keep": keep,
        "remove": remove,
        "patterns": patterns,
        "required_tokens": required_tokens,
        "minimum_structures": minimum_structures,
        "source_basenames": source_basenames,
        "checks": checks,
    }


def _source_sublayers(main_layer: Any, main_path: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for raw in main_layer.subLayerPaths:
        # Keep the short alias spelling. Path.resolve() would expand the
        # junction and reintroduce the Windows MAX_PATH failure we are fixing.
        relative = Path(str(raw).replace("/", os.sep))
        path = Path(os.path.abspath(relative if relative.is_absolute() else main_path.parent / relative))
        name = path.name
        if name in result:
            raise CityLiteError(f"duplicate official sublayer basename: {name}")
        if not path.is_file():
            raise CityLiteError(f"official sublayer path is missing: {path}")
        result[name] = path
    return result


def _author_filtered_props(
    *, source_props: Path, destination: Path, patterns: list[str], required_tokens: list[str], Sdf: Any
) -> dict[str, Any]:
    source = Sdf.Layer.FindOrOpen(str(source_props))
    if source is None:
        raise CityLiteError(f"cannot open prop source layer: {source_props}")
    props = source.GetPrimAtPath("/World/props")
    if props is None:
        raise CityLiteError("prop source layer has no /World/props prim")
    compiled = [re.compile(value, re.IGNORECASE) for value in patterns]
    rows: list[dict[str, Any]] = []
    kept_children: list[Any] = []
    for child in props.nameChildren.values():
        references = _references_in_subtree(child)
        keep = bool(references) and any(pattern.search(asset) for pattern in compiled for asset in references)
        rows.append({"prim_path": str(child.path), "reference_assets": sorted(set(references)), "decision": "keep" if keep else "remove"})
        if keep:
            kept_children.append(child)
    kept_assets = [asset.lower() for row in rows if row["decision"] == "keep" for asset in row["reference_assets"]]
    removed_assets = [asset.lower() for row in rows if row["decision"] == "remove" for asset in row["reference_assets"]]
    leaked = [token for token in required_tokens if any(token in asset for asset in kept_assets)]
    absent = [token for token in required_tokens if not any(token in asset for asset in removed_assets)]
    if leaked or absent:
        raise CityLiteError(f"named clutter classification failed; kept={leaked}, absent_from_removal={absent}")

    layer = Sdf.Layer.CreateNew(str(destination), args={"format": "usda"})
    if layer is None:
        raise CityLiteError(f"cannot create filtered prop layer: {destination}")
    world = Sdf.CreatePrimInLayer(layer, "/World")
    world.specifier = Sdf.SpecifierDef
    world.typeName = "Xform"
    output_props = Sdf.CreatePrimInLayer(layer, "/World/props")
    output_props.specifier = Sdf.SpecifierDef
    output_props.typeName = "Xform"
    for child in kept_children:
        output = Sdf.CreatePrimInLayer(layer, str(child.path))
        output.specifier = Sdf.SpecifierDef
        output.typeName = str(child.typeName or "Xform")
        output.referenceList.prependedItems = [Sdf.Reference(str(source_props), child.path)]
    layer.defaultPrim = "World"
    layer.customLayerData = {
        "scene_id": SCENE_ID,
        "role": "structural_props_only",
        "source_props_sha256": _sha256(source_props),
    }
    if not layer.Save():
        raise CityLiteError("failed to save the filtered prop layer")
    return {
        "kept": [row for row in rows if row["decision"] == "keep"],
        "removed": [row for row in rows if row["decision"] == "remove"],
        "kept_prim_count": len(kept_children),
        "removed_prim_count": len(rows) - len(kept_children),
        "named_clutter_tokens_removed": required_tokens,
    }


def _author_base_layer(*, destination: Path, keep_layers: list[Path], filtered_props: Path, Sdf: Any) -> None:
    layer = Sdf.Layer.CreateNew(str(destination), args={"format": "usda"})
    if layer is None:
        raise CityLiteError(f"cannot create City-Lite base: {destination}")
    # The derived layers move together from staging to their immutable output
    # root. Keep their internal arc relative so the move cannot leave a stale
    # staging reference behind.
    layer.subLayerPaths = [str(path) for path in keep_layers] + [f"./{filtered_props.name}"]
    world = Sdf.CreatePrimInLayer(layer, "/World")
    world.specifier = Sdf.SpecifierDef
    world.typeName = "Xform"
    layer.defaultPrim = "World"
    layer.customLayerData = {"scene_id": SCENE_ID, "role": "official_task_specific_lite_base"}
    if not layer.Save():
        raise CityLiteError("failed to save the City-Lite base layer")


def _author_final_layer(*, source_task: Path, base: Path, destination: Path, Sdf: Any) -> None:
    source = Sdf.Layer.FindOrOpen(str(source_task))
    if source is None:
        raise CityLiteError(f"cannot open source task scene: {source_task}")
    layer = Sdf.Layer.CreateNew(str(destination), args={"format": "usda"})
    if layer is None:
        raise CityLiteError(f"cannot create final City-Lite scene: {destination}")
    layer.TransferContent(source)
    city = layer.GetPrimAtPath("/World/City/Rivermark")
    if city is None:
        raise CityLiteError("source task scene has no /World/City/Rivermark reference prim")
    city.referenceList.ClearEdits()
    city.referenceList.prependedItems = [Sdf.Reference(f"./{base.name}")]
    data = dict(layer.customLayerData or {})
    data.update({"scene_id": SCENE_ID, "source_task_scene_sha256": _sha256(source_task)})
    layer.customLayerData = data
    if not layer.Save():
        raise CityLiteError("failed to save the final City-Lite scene")
    text = layer.ExportToString().lower()
    if "rivermark.usd@" in text and base.name.lower() not in text:
        raise CityLiteError("final scene retained the full-City reference")


def _probe_command(stage: Path, required: list[str], forbidden: list[str]) -> list[str]:
    command = [str(_resolve_isaac_python()), str(Path(__file__).resolve()), "probe-stage", "--usd", str(stage)]
    for value in required:
        command.extend(["--required-prim", value])
    for value in forbidden:
        command.extend(["--forbidden-prefix", value])
    return command


def _probe_stage(stage_path: Path, required: list[str], forbidden: list[str]) -> dict[str, Any]:
    Usd, _, _, bootstrap = _bootstrap_pxr()
    stage = Usd.Stage.Open(str(stage_path), Usd.Stage.LoadNone)
    if stage is None:
        raise CityLiteError(f"cannot compose City-Lite stage: {stage_path}")
    paths = [str(prim.GetPath()) for prim in stage.TraverseAll() if prim.IsActive()]
    required_status = {path: stage.GetPrimAtPath(path).IsValid() for path in required}
    forbidden_status = {
        prefix: not any(path == prefix or path.startswith(prefix.rstrip("/") + "/") for path in paths)
        for prefix in forbidden
    }
    checks = {
        "required_prims_present": all(required_status.values()),
        "forbidden_prefixes_absent": all(forbidden_status.values()),
        "stage_has_content": len(paths) > len(required),
    }
    return {
        "checks": checks,
        "active_prim_count": len(paths),
        "used_layer_count": len(stage.GetUsedLayers()),
        "required_prim_status": required_status,
        "forbidden_prefix_status": forbidden_status,
        "bootstrap": bootstrap,
    }


def _run_probe(stage: Path, required: list[str], forbidden: list[str]) -> dict[str, Any]:
    completed = subprocess.run(
        _probe_command(stage, required, forbidden),
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise CityLiteError(f"stage probe produced invalid JSON: {completed.stdout[-800:]}") from exc
    unresolved_markers = ("could not open asset", "could not load", "unresolved reference", "could not open layer")
    diagnostic_lines = [
        line for line in completed.stderr.splitlines() if any(marker in line.lower() for marker in unresolved_markers)
    ]
    payload["process_returncode"] = completed.returncode
    payload["unresolved_diagnostic_count"] = len(diagnostic_lines)
    payload["unresolved_diagnostics"] = diagnostic_lines[:100]
    payload["stderr_sha256"] = hashlib.sha256(completed.stderr.encode("utf-8")).hexdigest()
    payload["checks"]["probe_process_passed"] = completed.returncode == 0
    payload["checks"]["zero_active_unresolved_diagnostics"] = not diagnostic_lines
    return payload


def _deactivate_unresolved_prop_prims(
    *, filtered_props: Path, diagnostic_lines: list[str], Sdf: Any
) -> list[dict[str, str]]:
    """Author strong inactive overrides for unresolved nested prop children."""

    source_prefix = "/World/City/Rivermark/props"
    destination_prefix = "/World/props"
    paths: set[str] = set()
    for line in diagnostic_lines:
        match = re.search(r"In <([^>]+)>:\s+Could not open asset", line, flags=re.IGNORECASE)
        if match is None:
            continue
        source_path = match.group(1)
        if source_path == source_prefix or not source_path.startswith(source_prefix + "/"):
            continue
        relative = source_path[len(source_prefix) :].lstrip("/")
        direct_child = relative.split("/", 1)[0]
        if direct_child:
            paths.add(destination_prefix + "/" + direct_child)
    if not paths:
        return []
    layer = Sdf.Layer.FindOrOpen(str(filtered_props))
    if layer is None:
        raise CityLiteError(f"cannot reopen filtered props for nested overrides: {filtered_props}")
    rows: list[dict[str, str]] = []
    for destination_path in sorted(paths):
        prim = Sdf.CreatePrimInLayer(layer, destination_path)
        prim.active = False
        rows.append(
            {
                "composed_prim_path": source_prefix + destination_path[len(destination_prefix) :],
                "override_prim_path": destination_path,
                "decision": "remove_structural_instance_with_unresolved_nested_asset",
            }
        )
    if not layer.Save():
        raise CityLiteError("failed to save nested unresolved-prop overrides")
    return rows


def construct(
    *,
    source_city: Path,
    source_alias_root: Path,
    source_task: Path,
    inventory_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    source_city = _reject_unsafe_path(source_city, "official City source")
    source_task = _reject_unsafe_path(source_task, "task scene source", project_local=True)
    inventory_path = _reject_unsafe_path(inventory_path, "City-Lite inventory", project_local=True)
    output_root = _reject_unsafe_path(output_root, "City-Lite output", project_local=True)
    for label, path in (("official City source", source_city), ("task scene source", source_task), ("inventory", inventory_path)):
        if not path.is_file():
            raise CityLiteError(f"{label} is missing: {path}")
    if output_root.exists():
        raise CityLiteError(f"refusing to reuse immutable output root: {output_root}")

    alias_root = Path(os.path.abspath(source_alias_root))
    alias_city = alias_root / "rivermark.usd"
    if not alias_root.is_dir() or not alias_city.is_file():
        raise CityLiteError(f"short source alias must contain rivermark.usd: {alias_root}")
    if len(str(alias_city)) >= 180:
        raise CityLiteError(f"source alias is not short enough for nested Windows USD paths: {alias_city}")
    if _sha256(alias_city) != _sha256(source_city):
        raise CityLiteError("short source alias does not resolve to the bound official rivermark.usd")

    _, Sdf, _, bootstrap = _bootstrap_pxr()
    main_path, _, main_layer = _resolve_payload_layer(alias_city, Sdf)
    inventory = _read_json(inventory_path)
    classification = _validate_inventory(inventory, main_layer)
    sublayers = _source_sublayers(main_layer, main_path)
    staging = output_root.parent / f".{output_root.name}.staging-{os.getpid()}"
    if staging.exists():
        raise CityLiteError(f"staging path already exists: {staging}")
    staging.mkdir(parents=True, exist_ok=False)
    try:
        filtered_props = staging / "rivermark_city_lite_structural_props_v1.usda"
        base = staging / "rivermark_city_lite_base_v1.usda"
        final = staging / "hi_fi_search_rescue_rivermark_city_lite_v1.usda"
        prop_inventory = _author_filtered_props(
            source_props=sublayers["sub_props.usd"],
            destination=filtered_props,
            patterns=classification["patterns"],
            required_tokens=classification["required_tokens"],
            Sdf=Sdf,
        )
        keep_layers = [sublayers[name] for name in classification["keep"]]
        _author_base_layer(destination=base, keep_layers=keep_layers, filtered_props=filtered_props, Sdf=Sdf)
        _author_final_layer(source_task=source_task, base=base, destination=final, Sdf=Sdf)

        required = [str(value) for value in inventory.get("required_composed_prims") or []]
        forbidden = [str(value) for value in inventory.get("forbidden_composed_prefixes") or []]
        nested_prop_removals: list[dict[str, str]] = []
        probe = _run_probe(final, required, forbidden)
        for _ in range(32):
            if int(probe.get("unresolved_diagnostic_count", -1)) == 0:
                break
            rows = _deactivate_unresolved_prop_prims(
                filtered_props=filtered_props,
                diagnostic_lines=list(probe.get("unresolved_diagnostics") or []),
                Sdf=Sdf,
            )
            if not rows:
                break
            prior = {row["override_prim_path"] for row in nested_prop_removals}
            fresh = [row for row in rows if row["override_prim_path"] not in prior]
            if not fresh:
                break
            nested_prop_removals.extend(fresh)
            probe = _run_probe(final, required, forbidden)
        prop_inventory["removed_unresolved_nested_props"] = nested_prop_removals
        prop_inventory["removed_unresolved_nested_prop_count"] = len(nested_prop_removals)
        prop_inventory["retained_structural_prop_count"] = (
            int(prop_inventory["kept_prim_count"]) - len(nested_prop_removals)
        )
        checks = {
            **classification["checks"],
            "source_files_bound": True,
            "kept_sublayers_exist": all(path.is_file() for path in keep_layers),
            "filtered_props_nonempty": prop_inventory["kept_prim_count"] > 0,
            "minimum_clean_structural_props_retained": int(prop_inventory["retained_structural_prop_count"])
            >= int(classification["minimum_structures"]),
            "named_clutter_removed": bool(prop_inventory["named_clutter_tokens_removed"]),
            "derived_internal_arcs_are_relative": (
                f"./{base.name}" in Sdf.Layer.FindOrOpen(str(final)).ExportToString()
                and f"./{filtered_props.name}" in Sdf.Layer.FindOrOpen(str(base)).ExportToString()
            ),
            "no_staging_arc_before_move": all(
                ".staging-" not in candidate.read_text(encoding="utf-8").lower()
                for candidate in (base, final)
            ),
            "probe_passed": all(dict(probe.get("checks") or {}).values()),
        }
        contract_path = staging / "rivermark_city_lite_scene_contract_v1.json"
        final_root = output_root.resolve()
        contract = {
            "schema": SCHEMA,
            "scene_id": SCENE_ID,
            "scene_version": "1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "gate_status": "pass_city_lite_static_construction" if all(checks.values()) else "fail_city_lite_static_construction",
            "source_official_city_usd": _binding(source_city),
            "source_short_alias_city_usd": _binding(alias_city, preserve_path=True),
            "source_official_main_payload_via_short_alias": _binding(main_path, preserve_path=True),
            "source_task_scene": _binding(source_task),
            "derivation_inventory": _binding(inventory_path),
            "derivation_script": _binding(Path(__file__).resolve()),
            "outputs": {
                "filtered_structural_props_usd": _binding(filtered_props, final_path=final_root / filtered_props.name),
                "city_lite_base_usd": _binding(base, final_path=final_root / base.name),
                "final_combined_usd": _binding(final, final_path=final_root / final.name),
            },
            "sublayers": {
                "kept": [_binding(path) for path in keep_layers],
                "removed": [_binding(sublayers[name]) for name in classification["remove"]],
            },
            "prop_inventory": prop_inventory,
            "stage_probe": probe,
            "checks": checks,
            "permissions": {
                "scene_runtime_admission": False,
                "c3_rollout": False,
                "formal_collection": False,
                "c3_training": False,
                "c4": False,
                "c5": False,
                "validation64": False,
                "blind128": False,
            },
            "isaac_started": False,
            "simulation_app_started": False,
            "bootstrap": bootstrap,
            "claim_boundary": "Static construction of RIVERMARK_CITY_LITE_v1 only. Results are scoped to City-Lite and do not establish full official Rivermark City, runtime physics, LiDAR, visibility, target, route, safety, C3, validation, or blind claims.",
        }
        contract["payload_sha256"] = _canonical({key: value for key, value in contract.items() if key != "payload_sha256"})
        _atomic_json(contract_path, contract)
        if not all(checks.values()):
            failed = [name for name, value in checks.items() if not value]
            raise CityLiteError(
                "City-Lite static construction failed: "
                + ", ".join(failed)
                + f"; probe_checks={probe.get('checks')}; required={probe.get('required_prim_status')}; "
                + f"unresolved={probe.get('unresolved_diagnostics', [])[:3]}"
            )
        os.replace(staging, output_root)
        moved_contract = output_root / contract_path.name
        contract = _read_json(moved_contract)
        final_probe = _run_probe(output_root / final.name, required, forbidden)
        contract["stage_probe"] = final_probe
        contract["checks"]["post_move_probe_passed"] = all(
            dict(final_probe.get("checks") or {}).values()
        )
        contract["checks"]["post_move_zero_active_unresolved"] = (
            int(final_probe.get("unresolved_diagnostic_count", -1)) == 0
        )
        contract["checks"]["post_move_no_staging_arcs"] = all(
            ".staging-" not in (output_root / name).read_text(encoding="utf-8").lower()
            for name in (base.name, final.name)
        )
        contract["gate_status"] = (
            "pass_city_lite_static_construction"
            if all(dict(contract["checks"]).values())
            else "fail_city_lite_static_construction"
        )
        contract["payload_sha256"] = _canonical(
            {key: value for key, value in contract.items() if key != "payload_sha256"}
        )
        _atomic_json(moved_contract, contract)
        if contract["gate_status"] != "pass_city_lite_static_construction":
            failed = [name for name, value in dict(contract["checks"]).items() if not value]
            raise CityLiteError("City-Lite post-move validation failed: " + ", ".join(failed))
        return validate_contract(moved_contract)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def validate_contract(path: Path, *, require_runtime_admission: bool = False) -> dict[str, Any]:
    path = _reject_unsafe_path(path, "City-Lite scene contract", project_local=True)
    payload = _read_json(path)
    stored = str(payload.get("payload_sha256") or "")
    calculated = _canonical({key: value for key, value in payload.items() if key != "payload_sha256"})
    if payload.get("schema") != SCHEMA or payload.get("scene_id") != SCENE_ID or stored != calculated:
        raise CityLiteError("City-Lite scene contract schema, scene ID, or payload hash is invalid")
    if payload.get("gate_status") not in {"pass_city_lite_static_construction", "pass_city_lite_runtime_admission"}:
        raise CityLiteError("City-Lite scene contract is not a pass")
    if require_runtime_admission and payload.get("gate_status") != "pass_city_lite_runtime_admission":
        raise CityLiteError("runnable dispatch requires a separate pass_city_lite_runtime_admission contract")
    output_bindings = dict(payload.get("outputs") or {})
    for binding in (
        payload.get("source_official_city_usd"),
        payload.get("source_short_alias_city_usd"),
        payload.get("source_official_main_payload_via_short_alias"),
        payload.get("source_task_scene"),
        payload.get("derivation_inventory"),
        payload.get("derivation_script"),
        *output_bindings.values(),
    ):
        row = dict(binding or {})
        source = Path(str(row.get("path") or ""))
        if not source.is_file() or str(row.get("sha256") or "") != _sha256(source):
            raise CityLiteError(f"City-Lite source/output binding drifted: {source}")
    if not all(dict(payload.get("checks") or {}).values()):
        raise CityLiteError("City-Lite static checks are not all true")
    final_path = Path(str(dict(output_bindings.get("final_combined_usd") or {}).get("path") or "")).resolve()
    base_path = Path(str(dict(output_bindings.get("city_lite_base_usd") or {}).get("path") or "")).resolve()
    if path.parent.resolve() != final_path.parent or base_path.parent != final_path.parent:
        raise CityLiteError("derived City-Lite layers and contract must share one immutable output root")
    for layer_path in (base_path, final_path):
        layer_text = layer_path.read_text(encoding="utf-8").lower()
        if ".staging-" in layer_text:
            raise CityLiteError(f"derived City-Lite layer contains a stale staging arc: {layer_path}")
    recorded_probe = dict(payload.get("stage_probe") or {})
    required = list(dict(recorded_probe.get("required_prim_status") or {}))
    forbidden = list(dict(recorded_probe.get("forbidden_prefix_status") or {}))
    current_probe = _run_probe(final_path, required, forbidden)
    if (
        not all(dict(current_probe.get("checks") or {}).values())
        or int(current_probe.get("unresolved_diagnostic_count", -1)) != 0
    ):
        raise CityLiteError(
            "final-location City-Lite composition probe failed: "
            f"checks={current_probe.get('checks')}; unresolved={current_probe.get('unresolved_diagnostics', [])[:3]}"
        )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    construct_parser = sub.add_parser("construct")
    construct_parser.add_argument("--source-city-usd", required=True, type=Path)
    construct_parser.add_argument("--source-alias-root", required=True, type=Path)
    construct_parser.add_argument("--source-task-usd", required=True, type=Path)
    construct_parser.add_argument("--inventory", required=True, type=Path)
    construct_parser.add_argument("--output-root", required=True, type=Path)
    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("--contract", required=True, type=Path)
    validate_parser.add_argument("--require-runtime-admission", action="store_true")
    probe = sub.add_parser("probe-stage", help=argparse.SUPPRESS)
    probe.add_argument("--usd", required=True, type=Path)
    probe.add_argument("--required-prim", action="append", default=[])
    probe.add_argument("--forbidden-prefix", action="append", default=[])
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "construct":
            payload = construct(
                source_city=args.source_city_usd,
                source_alias_root=args.source_alias_root,
                source_task=args.source_task_usd,
                inventory_path=args.inventory,
                output_root=args.output_root,
            )
        elif args.command == "validate":
            payload = validate_contract(args.contract, require_runtime_admission=args.require_runtime_admission)
        else:
            payload = _probe_stage(args.usd.resolve(), list(args.required_prim), list(args.forbidden_prefix))
    except (CityLiteError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
