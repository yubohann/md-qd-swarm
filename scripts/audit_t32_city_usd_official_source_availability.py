"""Audit whether the public official Isaac 5.1 source serves every missing City USD.

This diagnostic is read-only network I/O: it issues HTTP HEAD requests only.
It consumes the immutable local asset-resolution audit and never downloads,
writes, substitutes, or starts Isaac.  It separates a local packaging omission
from an upstream official-source omission before anyone attempts recovery.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_BASE = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": _sha(path), "size_bytes": path.stat().st_size}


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


def _remote_relative(asset_path: str) -> str:
    parts = Path(asset_path).parts
    try:
        start = next(index for index, part in enumerate(parts) if part.lower() == "extracted")
    except StopIteration as exc:
        raise ValueError(f"missing extracted package marker: {asset_path}") from exc
    return Path(*parts[start + 1 :]).as_posix()


def _head(relative: str) -> dict[str, Any]:
    url = OFFICIAL_BASE + relative
    request = Request(url, method="HEAD")
    try:
        with urlopen(request, timeout=30) as response:
            return {"url": url, "http_status": int(response.status), "content_length": response.headers.get("Content-Length"), "content_type": response.headers.get("Content-Type"), "available": 200 <= int(response.status) < 300}
    except HTTPError as error:
        return {"url": url, "http_status": int(error.code), "content_length": error.headers.get("Content-Length") if error.headers else None, "content_type": error.headers.get("Content-Type") if error.headers else None, "available": False}
    except (URLError, TimeoutError, OSError) as error:
        return {"url": url, "http_status": None, "network_error": repr(error), "available": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    audit_path, output = args.resolution_audit.resolve(), args.output.resolve()
    if not audit_path.is_file():
        parser.error(f"resolution audit does not exist: {audit_path}")
    if output.drive.upper() == "F:" or not output.is_relative_to(ROOT.resolve()):
        parser.error("output must be project-local and never on F:")
    if not 1 <= args.workers <= 16:
        parser.error("workers must be 1..16")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("gate_status") != "fail_city_usd_asset_resolution":
        parser.error("official-source audit requires the failed local asset-resolution audit")
    paths = sorted({str(row.get("asset_path") or "") for row in audit.get("unresolved_references") or []})
    if not paths:
        parser.error("resolution audit contains no missing asset paths")
    relatives = {path: _remote_relative(path) for path in paths}
    responses: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="official-usd-head") as pool:
        futures = {pool.submit(_head, relative): path for path, relative in relatives.items()}
        for future in as_completed(futures):
            source_path = futures[future]
            responses[source_path] = future.result()
    rows = [
        {"asset_path_logged": path, "official_relative_path": relatives[path], **responses[path]}
        for path in paths
    ]
    statuses: dict[str, int] = {}
    for row in rows:
        key = "network_error" if row.get("http_status") is None else str(row["http_status"])
        statuses[key] = statuses.get(key, 0) + 1
    available_count = sum(bool(row["available"]) for row in rows)
    payload = {
        "schema": "md_qd_swarm_t32_city_usd_official_source_availability_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entrypoint": _binding(Path(__file__)),
        "resolution_audit": _binding(audit_path),
        "official_base_url": OFFICIAL_BASE,
        "request_method": "HEAD",
        "asset_count": len(rows),
        "available_count": available_count,
        "http_status_counts": dict(sorted(statuses.items())),
        "assets": rows,
        "checks": {
            "resolution_audit_is_failed_local_asset_gate": True,
            "all_missing_assets_available_from_public_official_source": available_count == len(rows),
            "no_download_or_isaac_started": True,
            "f_drive_not_used": True,
        },
        "gate_status": (
            "pass_city_usd_official_source_available"
            if available_count == len(rows)
            else "fail_city_usd_official_source_incomplete"
        ),
        "required_next_step": (
            "Use a complete version-matched official distribution only if every leaf resolves; otherwise obtain a new official package release or escalation source. "
            "Do not substitute files, alter the scene, or start a new rollout."
        ),
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "Read-only network availability audit; not a package download, scene repair, Isaac execution, collection, training, RL, QD, validation or blind result.",
    }
    _write_new(output, payload)
    print(json.dumps({"output": str(output), "gate_status": payload["gate_status"], "available_count": available_count, "asset_count": len(rows), "status_counts": payload["http_status_counts"]}, indent=2))
    return 0 if available_count == len(rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
