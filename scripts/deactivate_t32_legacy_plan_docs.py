"""Archive and deactivate legacy numbered T32 narrative plans without deletion."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
ACTIVE_PLAN = PLAN / "00_ACTIVE_EXECUTION_AUTHORITY_2026-07-12.md"
ARCHIVE_ROOT = ROOT.parent / "_archive_t32_split_plans_deactivated_20260712"
REGISTRY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
LEGACY_NAME = re.compile(r"^(?:0[0-9]|1[0-9])_.*\.md$", re.IGNORECASE)
MARKER = "<!-- T32-LEGACY-DOCUMENT: INACTIVE -->"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", delete=False, dir=path.parent
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _legacy_documents() -> list[Path]:
    return sorted(
        path
        for path in PLAN.glob("*.md")
        if LEGACY_NAME.fullmatch(path.name) and path.name != ACTIVE_PLAN.name
    )


def run() -> dict[str, Any]:
    if not ACTIVE_PLAN.is_file():
        raise RuntimeError(f"active replacement plan is missing: {ACTIVE_PLAN}")
    documents = _legacy_documents()
    if len(documents) != 21:
        raise RuntimeError(f"expected 21 legacy numbered plans, found {len(documents)}")

    rows: list[dict[str, Any]] = []
    for source in documents:
        destination = ARCHIVE_ROOT / source.name
        source_text = source.read_text(encoding="utf-8-sig")
        marked = source_text.startswith(MARKER)
        if marked:
            if not destination.is_file():
                raise RuntimeError(f"inactive source has no immutable archive: {source}")
            original_hash = _sha256(destination)
        else:
            original_hash = _sha256(source)
            if destination.exists():
                if _sha256(destination) != original_hash:
                    raise RuntimeError(f"archive collision has different content: {destination}")
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
            header = (
                f"{MARKER}\n"
                "> **INACTIVE HISTORICAL PLAN.** Retained for provenance only. "
                "It must not authorize code, configuration, parameters, experiments, or claims. "
                "Use 00_ACTIVE_EXECUTION_AUTHORITY_2026-07-12.md, CURRENT_STATUS.json, "
                "the machine contract, and the experiment registry instead.\n\n"
            )
            _atomic_write(source, header + source_text)
        archive_hash = _sha256(destination)
        if archive_hash != original_hash:
            raise RuntimeError(f"archive hash verification failed: {destination}")
        rows.append({
            "legacy_path": str(source.relative_to(ROOT)).replace("\\", "/"),
            "archive_path": str(destination.relative_to(ROOT.parent)).replace("\\", "/"),
            "original_sha256": original_hash,
            "archive_sha256": archive_hash,
            "inactive_current_sha256": _sha256(source),
            "inactive_marker": MARKER,
            "status": "inactive_historical_only",
        })

    payload = {
        "schema": "md_qd_swarm_t32_active_document_authority_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass_legacy_plans_archived_and_deactivated",
        "active_documents": [
            "T32_SPLIT_PLANS_2026-07-07/00_ACTIVE_EXECUTION_AUTHORITY_2026-07-12.md",
            "T32_SPLIT_PLANS_2026-07-07/CURRENT_STATUS.json",
            "T32_SPLIT_PLANS_2026-07-07/CURRENT_STATUS.md",
            "T32_SPLIT_PLANS_2026-07-07/T32_MACHINE_CONTRACT_2026-07-11.json",
            "T32_SPLIT_PLANS_2026-07-07/EXPERIMENT_REGISTRY.yaml",
            "T32_SPLIT_PLANS_2026-07-07/T32_LAYOUT_SPLIT_AND_BUDGET_CONTRACT_2026-07-12.json",
        ],
        "archive_root": str(ARCHIVE_ROOT.relative_to(ROOT.parent)).replace("\\", "/"),
        "legacy_document_count": len(rows),
        "legacy_documents": rows,
        "rule": (
            "Only active_documents may provide narrative execution authority. Every listed "
            "legacy document is copied byte-for-byte before its inactive marker is written in place."
        ),
    }
    _atomic_write(REGISTRY, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


if __name__ == "__main__":
    result = run()
    print(json.dumps({
        "gate_status": result["gate_status"],
        "legacy_document_count": result["legacy_document_count"],
        "registry": str(REGISTRY),
        "archive_root": str(ARCHIVE_ROOT),
    }, indent=2))

