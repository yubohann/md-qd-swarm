"""Create a fail-closed recovery inventory for incomplete Rivermark City assets.

This is deliberately a CPU-only provenance audit.  It consumes an immutable
runtime asset-resolution audit and checks each missing leaf against the active
asset package, the supplied read-only E: mirror, the package manifest, and the
Rivermark asset declarations.  It never copies, rewrites, substitutes, or
removes USD files.  A passing inventory does *not* authorize Isaac: it only
identifies whether a byte-identifiable local recovery source exists.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable audit artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _normalize_catalogue_path(value: str) -> str:
    return value.strip().replace("\\", "/").lstrip("/")


def _find_paths_by_name(root: Path, names: set[str]) -> dict[str, list[Path]]:
    """Search only explicitly authorised C:/E: roots; never fall through to F:."""
    found: dict[str, list[Path]] = defaultdict(list)
    if not root.is_dir():
        return found
    for path in root.rglob("*.usd"):
        if path.name in names:
            found[path.name].append(path)
    return dict(found)


def _relative_to_extracted(path: Path) -> Path:
    parts = path.parts
    try:
        index = next(i for i, part in enumerate(parts) if part.lower() == "extracted")
    except StopIteration as exc:
        raise ValueError(f"asset path has no extracted package root: {path}") from exc
    return Path(*parts[index + 1 :])


def _package_files(asset_root: Path) -> tuple[Path, Path]:
    rivermark = asset_root / "Assets" / "Isaac" / "5.1" / "Isaac" / "Environments" / "Outdoor" / "Rivermark" / "dsready_content"
    return rivermark / "nv_content" / "manifest.csv", rivermark / "nv_core" / "common_tools" / "world_ingest" / "rr_assets.usda"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution-audit", type=Path, required=True)
    parser.add_argument("--active-asset-root", type=Path, required=True)
    parser.add_argument("--mirror-asset-root", type=Path, required=True)
    parser.add_argument("--search-root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    audit_path = args.resolution_audit.resolve()
    active_root = args.active_asset_root.resolve()
    mirror_root = args.mirror_asset_root.resolve()
    search_roots = [path.resolve() for path in args.search_root]
    output = args.output.resolve()
    if not audit_path.is_file():
        parser.error(f"missing resolution audit: {audit_path}")
    if not active_root.is_dir() or not mirror_root.is_dir():
        parser.error("active and mirror asset roots must both exist")
    if output.drive.upper() == "F:" or not output.is_relative_to(ROOT.resolve()):
        parser.error("output must be under the project root and never on F:")
    if any(path.drive.upper() == "F:" for path in search_roots):
        parser.error("F: is a read-only backup and cannot be searched as a recovery source")

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    unresolved = audit.get("unresolved_references")
    if not isinstance(unresolved, list) or not unresolved:
        parser.error("resolution audit contains no unresolved references")
    if audit.get("gate_status") != "fail_city_usd_asset_resolution":
        parser.error("inventory is reserved for a failed City asset-resolution audit")

    active_manifest, active_rr_assets = _package_files(active_root)
    mirror_manifest, mirror_rr_assets = _package_files(mirror_root)
    package_files = [active_manifest, active_rr_assets, mirror_manifest, mirror_rr_assets]
    if not all(path.is_file() for path in package_files):
        missing = [str(path) for path in package_files if not path.is_file()]
        parser.error(f"required package catalogue is missing: {missing}")

    with active_manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        manifest_rows = list(csv.DictReader(stream))
    active_catalogue = {
        _normalize_catalogue_path(str(row.get("_Path", "")))
        for row in manifest_rows
        if _normalize_catalogue_path(str(row.get("_Path", "")))
    }
    active_rr_text = active_rr_assets.read_text(encoding="utf-8", errors="replace").replace("\\", "/")
    mirror_rr_text = mirror_rr_assets.read_text(encoding="utf-8", errors="replace").replace("\\", "/")

    by_asset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in unresolved:
        by_asset[str(row["asset_path"])].append(row)
    names = {Path(path).name for path in by_asset}
    discovered = {str(root): _find_paths_by_name(root, names) for root in search_roots}

    records: list[dict[str, Any]] = []
    for asset_path, refs in sorted(by_asset.items()):
        expected = Path(asset_path)
        expected_relative = _relative_to_extracted(expected)
        active_expected = active_root / expected_relative
        mirror_expected = mirror_root / expected_relative
        # Catalogues use paths relative to dsready_content/nv_content.
        text = expected_relative.as_posix()
        marker = "Rivermark/dsready_content/nv_content/"
        rel_nv_content = text.split(marker, 1)[1] if marker in text else ""
        catalogue_key = f"nv_content/{rel_nv_content}" if rel_nv_content else ""
        leaf = expected.name
        candidates = {
            root: [
                {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}
                for path in paths.get(leaf, [])
            ]
            for root, paths in discovered.items()
        }
        records.append(
            {
                "asset_path_logged": asset_path,
                "asset_relative_to_extracted": expected_relative.as_posix(),
                "asset_relative_to_nv_content": rel_nv_content,
                "leaf_name": leaf,
                "active_expected_path": str(active_expected),
                "active_expected_exists": active_expected.is_file(),
                "mirror_expected_path": str(mirror_expected),
                "mirror_expected_exists": mirror_expected.is_file(),
                "active_manifest_declares_asset": catalogue_key in active_catalogue,
                "active_rr_assets_declares_asset": bool(rel_nv_content and rel_nv_content in active_rr_text),
                "mirror_rr_assets_declares_asset": bool(rel_nv_content and rel_nv_content in mirror_rr_text),
                "reference_instances": len(refs),
                "runtime_log_events": sum(int(row.get("occurrence_count", 0)) for row in refs),
                "context_classes": sorted({str(row.get("context_class", "")) for row in refs}),
                "local_candidate_sources": candidates,
            }
        )

    exact_missing_both = [record for record in records if not record["active_expected_exists"] and not record["mirror_expected_exists"]]
    no_candidate_anywhere = [
        record
        for record in records
        if not any(record["local_candidate_sources"].values())
    ]
    declared_missing_both = [
        record
        for record in exact_missing_both
        if record["active_manifest_declares_asset"] or record["active_rr_assets_declares_asset"]
    ]
    unindexed_missing = [
        record
        for record in records
        if not record["active_manifest_declares_asset"] and not record["active_rr_assets_declares_asset"]
    ]
    class_count = Counter()
    for record in records:
        for context in record["context_classes"]:
            class_count[context] += 1

    checks = {
        "runtime_audit_is_failed_asset_resolution": True,
        "active_and_mirror_catalogues_present": True,
        "all_missing_assets_absent_at_expected_active_and_mirror_paths": len(exact_missing_both) == len(records),
        "catalogue_declaration_coverage_is_recorded": True,
        "unindexed_missing_assets_are_explicitly_reported": True,
        "no_local_candidate_source_in_authorized_c_or_e_search_roots": len(no_candidate_anywhere) == len(records),
        "f_drive_not_used": True,
    }
    payload = {
        "schema": "md_qd_swarm_t32_city_usd_asset_recovery_inventory_v1",
        "resolution_audit": _binding(audit_path),
        "active_asset_root": str(active_root),
        "mirror_asset_root": str(mirror_root),
        "search_roots": [str(path) for path in search_roots],
        "package_catalogues": {str(path): _binding(path) for path in package_files},
        "missing_unique_assets": len(records),
        "missing_reference_instances": len(unresolved),
        "catalogue_coverage": {
            "declared_by_manifest_or_rr_assets": len(declared_missing_both),
            "not_declared_by_manifest_or_rr_assets": len(unindexed_missing),
            "unindexed_leaf_names": [record["leaf_name"] for record in unindexed_missing],
        },
        "context_class_asset_counts": dict(sorted(class_count.items())),
        "assets": records,
        "checks": checks,
        "gate_status": "fail_city_asset_recovery_inventory_no_complete_local_source",
        "required_next_step": (
            "Obtain a complete, version-matched official Rivermark/DriveSim asset distribution outside this audit; "
            "then create a versioned recovered package and run static geometry, collision, sensor, route and target impact audits. "
            "Do not substitute leaves, edit the scene, resume the interrupted shard, or start Isaac from this inventory."
        ),
        "claim_boundary": (
            "CPU-only source inventory. It confirms a local package-completeness failure and does not authorize recovery, "
            "rollout, collection, C3 training, RL, QD, validation or blind evaluation."
        ),
    }
    _write_new(output, payload)
    print(json.dumps({"output": str(output), "gate_status": payload["gate_status"], "checks": checks}, indent=2))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
