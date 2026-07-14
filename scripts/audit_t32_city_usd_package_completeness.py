"""Fail-closed completeness admission for a Rivermark City asset package.

The earlier runtime-resolution audit can only discover files reached by one
episode.  This checker closes that blind spot: it verifies both every asset
path declared by the package's runtime ``nv_content/manifest.csv`` and every
leaf previously reached by the failed runtime audit before a package can be
accepted for a fresh City C3 dispatch.  It also reports discrepancies in the
broader ``file_list.txt`` but does not treat its build-time thumbnails and
bytecode rows as runtime asset obligations.  It is deliberately CPU-only and
never starts Isaac, downloads an asset, copies a leaf, or changes a USD
reference.

The checker is an *admission* gate, not a repair tool.  A failed package must
be replaced by a complete official distribution; missing files must never be
silently substituted or removed.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
    }


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable audit artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", delete=False, dir=path.parent
        ) as stream:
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


def _normalise_declared_path(raw: str) -> str:
    """Return a safe path relative to dsready_content, or raise ValueError."""
    value = raw.strip().replace("\\", "/")
    if not value:
        raise ValueError("blank catalogue path")
    # ``file_list.txt`` uses leading slash paths relative to dsready_content.
    value = value.lstrip("/")
    pure = PurePosixPath(value)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        raise ValueError(f"unsafe catalogue path: {raw!r}")
    if not pure.parts or pure.parts[0] not in {"nv_content", "nv_core"}:
        raise ValueError(f"catalogue path escapes dsready namespaces: {raw!r}")
    return pure.as_posix()


def _extension(path: str) -> str:
    suffix = PurePosixPath(path).suffix.lower()
    return suffix or "[no_extension]"


def _parse_file_list(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    declared: list[str] = []
    invalid: list[dict[str, Any]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8", errors="strict").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            declared.append(_normalise_declared_path(raw))
        except ValueError as error:
            invalid.append({"line": line_number, "raw": raw, "reason": str(error)})
    return declared, invalid


def _parse_manifest(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    declared: list[str] = []
    invalid: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for line_number, row in enumerate(csv.DictReader(stream), 2):
            raw = str(row.get("_Path", "")).strip()
            if not raw:
                continue
            try:
                declared.append(_normalise_declared_path(raw))
            except ValueError as error:
                invalid.append({"line": line_number, "raw": raw, "reason": str(error)})
    return declared, invalid


def _missing_records(content_root: Path, paths: list[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for relative in sorted(set(paths)):
        candidate = content_root.joinpath(*PurePosixPath(relative).parts)
        if not candidate.is_file():
            records.append(
                {
                    "relative_path": relative,
                    "extension": _extension(relative),
                    "expected_path": str(candidate),
                    "exists": False,
                    "is_symlink": candidate.is_symlink(),
                }
            )
    return records


def _runtime_required_paths(path: Path) -> list[str]:
    audit = json.loads(path.read_text(encoding="utf-8"))
    if audit.get("gate_status") != "fail_city_usd_asset_resolution":
        raise ValueError("required resolution audit is not the immutable failed City resolution audit")
    unresolved = audit.get("unresolved_references")
    if not isinstance(unresolved, list) or not unresolved:
        raise ValueError("required resolution audit contains no unresolved references")
    required: list[str] = []
    marker = "/dsready_content/"
    for row in unresolved:
        raw = str(row.get("asset_path") or "").replace("\\", "/")
        if marker not in raw:
            raise ValueError(f"runtime asset path is outside dsready_content: {raw!r}")
        required.append(_normalise_declared_path(raw.split(marker, 1)[1]))
    return required


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--asset-version", default="5.1")
    parser.add_argument("--required-resolution-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    asset_root = args.asset_root.resolve()
    resolution_audit = args.required_resolution_audit.resolve()
    output = args.output.resolve()
    if not asset_root.is_dir():
        parser.error(f"asset root does not exist: {asset_root}")
    if asset_root.drive.upper() == "F:":
        parser.error("F: is read-only and must not be accepted as an active asset root")
    if output.drive.upper() == "F:" or not output.is_relative_to(ROOT.resolve()):
        parser.error("output must be project-local and never on F:")
    if not resolution_audit.is_file():
        parser.error(f"required resolution audit does not exist: {resolution_audit}")

    content_root = (
        asset_root
        / "Assets"
        / "Isaac"
        / args.asset_version
        / "Isaac"
        / "Environments"
        / "Outdoor"
        / "Rivermark"
        / "dsready_content"
    )
    file_list = content_root / "file_list.txt"
    manifest = content_root / "nv_content" / "manifest.csv"
    if not file_list.is_file() or not manifest.is_file():
        missing_catalogues = [str(path) for path in (file_list, manifest) if not path.is_file()]
        parser.error(f"required Rivermark catalogues are absent: {missing_catalogues}")

    file_list_paths, file_list_invalid = _parse_file_list(file_list)
    manifest_paths, manifest_invalid = _parse_manifest(manifest)
    try:
        runtime_required_paths = _runtime_required_paths(resolution_audit)
    except ValueError as error:
        parser.error(str(error))
    duplicate_counts = Counter(file_list_paths)
    duplicate_paths = sorted(path for path, count in duplicate_counts.items() if count > 1)
    file_list_missing = _missing_records(content_root, file_list_paths)
    manifest_missing = _missing_records(content_root, manifest_paths)
    runtime_missing = _missing_records(content_root, runtime_required_paths)
    file_list_path_set = set(file_list_paths)
    manifest_only = sorted(set(manifest_paths) - file_list_path_set)
    missing_by_extension = Counter(record["extension"] for record in file_list_missing)

    admission_checks = {
        "asset_root_exists": True,
        "required_catalogues_present": True,
        "manifest_has_no_unsafe_paths": not manifest_invalid,
        "all_manifest_entries_exist": not manifest_missing,
        "all_previously_unresolved_runtime_leaves_exist": not runtime_missing,
        "f_drive_not_used": True,
    }
    file_list_diagnostic = {
        "file_list_has_no_unsafe_or_unscoped_paths": not file_list_invalid,
        "file_list_has_no_duplicate_paths": not duplicate_paths,
        "all_file_list_entries_exist": not file_list_missing,
        "note": (
            "file_list.txt includes package-build/development rows such as thumbnails and bytecode. "
            "It is recorded for recovery review but is not used as a runtime-completeness pass condition; "
            "the runtime manifest and static USD-reference audits are authoritative."
        ),
    }
    passed = all(admission_checks.values())
    payload = {
        "schema": "md_qd_swarm_t32_city_usd_package_completeness_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entrypoint": _binding(Path(__file__)),
        "asset_root": str(asset_root),
        "asset_version": args.asset_version,
        "content_root": str(content_root),
        "catalogues": {"file_list": _binding(file_list), "manifest": _binding(manifest)},
        "required_resolution_audit": _binding(resolution_audit),
        "file_list": {
            "declared_path_count": len(file_list_paths),
            "unique_path_count": len(set(file_list_paths)),
            "invalid_rows": file_list_invalid,
            "duplicate_paths": duplicate_paths,
            "missing_path_count": len(file_list_missing),
            "missing_by_extension": dict(sorted(missing_by_extension.items())),
            "missing_paths": file_list_missing,
        },
        "manifest": {
            "declared_path_count": len(manifest_paths),
            "unique_path_count": len(set(manifest_paths)),
            "invalid_rows": manifest_invalid,
            "missing_path_count": len(manifest_missing),
            "missing_paths": manifest_missing,
            "paths_not_listed_by_file_list": manifest_only,
        },
        "prior_runtime_resolution": {
            "required_unique_path_count": len(set(runtime_required_paths)),
            "missing_path_count": len(runtime_missing),
            "missing_paths": runtime_missing,
        },
        "admission_checks": admission_checks,
        "file_list_diagnostic": file_list_diagnostic,
        "gate_status": (
            "pass_city_usd_package_completeness"
            if passed
            else "fail_city_usd_package_completeness"
        ),
        "required_next_step": (
            "Only a passing package may proceed to static USD reference, geometry, collision, sensor, target and route impact audits."
            if passed
            else "Replace this incomplete package with a complete version-matched official package; do not copy, substitute, remove, or remap leaves, and do not start Isaac."
        ),
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "CPU-only package-admission audit. It creates no scene, dispatch, rollout, collection, label, C3 training, RL, QD, validation or blind evidence.",
    }
    _write_new(output, payload)
    print(
        json.dumps(
            {
                "output": str(output),
                "gate_status": payload["gate_status"],
                "file_list_missing": len(file_list_missing),
                "manifest_missing": len(manifest_missing),
                "prior_runtime_missing": len(runtime_missing),
            },
            indent=2,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
