"""Audit layout-local target manifests before the E8g live runner consumes them.

The layout composer and target selector are intentionally separate from the
live simulator.  This audit closes that interface: it verifies that a public
manifest contains the scene inputs the simulator actually reads while keeping
all target coordinates evaluator-only in its paired hidden manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "paper_notes" / "t32_c3_runtime_manifest_bridge_smoke_20260712" / "runtime_manifest_bridge_audit.json"
SCHEMA = "md_qd_swarm_t32_rivermark_runtime_manifest_bridge_audit_v1"


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def _within(value: float, lower: float, upper: float) -> bool:
    return math.isfinite(value) and lower <= value <= upper


def _audit_pair(index_root: Path, row: dict[str, Any], geometry_owner: str) -> dict[str, Any]:
    detail = dict(row.get(geometry_owner) or {})
    public_path = (ROOT / str(detail.get("public_manifest") or "")).resolve()
    hidden_path = (ROOT / str(detail.get("hidden_manifest") or "")).resolve()
    errors: list[str] = []
    if not public_path.is_file() or not hidden_path.is_file():
        return {
            "layout_id": str(row.get("layout_id") or ""),
            "geometry_owner": geometry_owner,
            "errors": ["paired public/hidden manifest is missing"],
            "passed": False,
        }
    public = _read(public_path)
    hidden = _read(hidden_path)
    if str(public.get("layout_id")) != str(row.get("layout_id")):
        errors.append("public layout_id differs from target-pair index")
    if str(hidden.get("layout_id")) != str(row.get("layout_id")):
        errors.append("hidden layout_id differs from target-pair index")
    if str(public.get("geometry_owner")) != geometry_owner or str(hidden.get("geometry_owner")) != geometry_owner:
        errors.append("geometry owner differs across paired manifests")
    if public.get("policy_loadable") is not True or hidden.get("policy_loadable") is not False:
        errors.append("public/hidden policy-loadability contract is invalid")
    if public.get("target_coordinates_present") is not False:
        errors.append("public manifest claims target coordinates are present")
    public_text = public_path.read_text(encoding="utf-8-sig")
    if '"xyz_m"' in public_text or '"targets"' in public_text:
        errors.append("public manifest serializes evaluator-hidden target coordinates")
    starts = list(public.get("drone_starts") or [])
    if len(starts) != 8 or any(not isinstance(item, list) or len(item) != 3 for item in starts):
        errors.append("public manifest does not contain exactly eight 3D starts")
    if int(public.get("agent_count", -1)) != 8:
        errors.append("public manifest agent_count is not eight")
    volume = [float(value) for value in list(public.get("formal_scoring_volume_m") or [])]
    if len(volume) != 6 or not (volume[0] < volume[1] and volume[2] < volume[3] and volume[4] < volume[5]):
        errors.append("public scoring volume is not a valid 3D box")
    elif any(
        not (_within(float(start[0]), volume[0], volume[1]) and _within(float(start[1]), volume[2], volume[3]) and _within(float(start[2]), volume[4], volume[5]))
        for start in starts
    ):
        errors.append("a public drone start lies outside the public scoring volume")
    scene_path = Path(str(public.get("usd_path") or ""))
    if not scene_path.is_file():
        errors.append("public usd_path is missing")
    elif str(public.get("usd_sha256") or "") != _sha256(scene_path):
        errors.append("public USD hash is stale")
    target_ids = [str(value) for value in list(public.get("target_ids") or [])]
    hidden_targets = [dict(value) for value in list(hidden.get("targets") or []) if isinstance(value, dict)]
    hidden_ids = [str(value.get("target_id") or "") for value in hidden_targets]
    if int(public.get("target_count", -1)) != 32 or len(target_ids) != 32 or len(set(target_ids)) != 32:
        errors.append("public target ID contract is not exactly 32 unique IDs")
    if len(hidden_targets) != 32 or set(hidden_ids) != set(target_ids):
        errors.append("hidden target IDs do not match public target IDs")
    if any(not isinstance(value.get("xyz_m"), list) or len(value["xyz_m"]) != 3 for value in hidden_targets):
        errors.append("hidden evaluator manifest has malformed target coordinates")
    expected_public_hash = str(detail.get("public_manifest_sha256") or "")
    expected_hidden_hash = str(detail.get("hidden_manifest_sha256") or "")
    if expected_public_hash and expected_public_hash != _sha256(public_path):
        errors.append("target-pair index public hash is stale")
    if expected_hidden_hash and expected_hidden_hash != _sha256(hidden_path):
        errors.append("target-pair index hidden hash is stale")
    return {
        "layout_id": str(row.get("layout_id") or ""),
        "geometry_owner": geometry_owner,
        "public_manifest": {"path": str(public_path), "sha256": _sha256(public_path)},
        "hidden_manifest_evaluator_only": {"path": str(hidden_path), "sha256": _sha256(hidden_path)},
        "scene_usd": {"path": str(scene_path), "sha256": _sha256(scene_path)} if scene_path.is_file() else None,
        "errors": errors,
        "passed": not errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-pair-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    index_path = args.target_pair_index.resolve()
    try:
        index = _read(index_path)
        rows = [dict(row) for row in list(index.get("layouts") or []) if isinstance(row, dict)]
        reports = [_audit_pair(index_path.parent, row, owner) for row in rows for owner in ("G0", "G1")]
        errors = [f"{row['layout_id']}/{row['geometry_owner']}: {error}" for row in reports for error in row["errors"]]
        payload = {
            "schema": SCHEMA,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "target_pair_index": {"path": str(index_path), "sha256": _sha256(index_path)},
            "report_count": len(reports),
            "reports": reports,
            "errors": errors,
            "gate_status": "pass_runtime_manifest_bridge" if reports and not errors else "fail_runtime_manifest_bridge",
            "claim_boundary": "This validates only the manifest interface to the live runner. It does not establish physical safety, runtime headroom, learned policy quality, or a formal QD/RL result.",
        }
    except Exception as exc:
        payload = {
            "schema": SCHEMA,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "errors": [f"{type(exc).__name__}: {exc}"],
            "gate_status": "fail_runtime_manifest_bridge",
        }
    _write(args.output.resolve(), payload)
    print(json.dumps({"gate_status": payload["gate_status"], "report_count": payload.get("report_count", 0), "errors": payload.get("errors", [])}, indent=2))
    return 0 if payload["gate_status"] == "pass_runtime_manifest_bridge" else 2


if __name__ == "__main__":
    raise SystemExit(main())
