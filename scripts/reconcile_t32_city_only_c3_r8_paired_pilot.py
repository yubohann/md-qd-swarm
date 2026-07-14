"""Publish the r8 paired-pilot gate without reopening prior execution."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=True, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-audit", required=True, type=Path)
    args = parser.parse_args()
    audit_path = args.paired_audit.resolve()
    audit = _read(audit_path)
    if audit.get("schema") != "md_qd_swarm_t32_city_only_c3_r8_paired_pilot_audit_v1" or audit.get("gate_status") != "pass_city_only_c3_r8_paired_pilot_collection_block_preflight_only":
        raise ValueError("r8 paired pilot did not pass its collection-block-preflight-only gate")

    registry, status = _read(REGISTRY), _read(STATUS)
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "c4_allowed": False,
        "c5_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "city_only_c3_r8_next_collection_block_preflight_allowed": True,
        "c3_reason": "r8 seed2026079702 paired City-only pilot passed strict labels with non-default return differences. Only a new fresh collection-block CPU preflight is authorized; no rollout or training has been authorized yet.",
    })
    registry["current_permission"] = permission
    registry["city_only_c3_r8_paired_pilot_v1"] = {
        "status": "passed_new_collection_block_preflight_required",
        "within_city_only": True,
        "map_disjoint": False,
        "base_seed": 2026079702,
        "paired_pilot_audit": _binding(audit_path),
        "permissions": {"new_collection_block_cpu_preflight": True, "collection_rollout": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False},
        "claim_boundary": audit["claim_boundary"],
    }
    source_binding = dict(registry.get("c3_source_binding") or {})
    source_binding["city_only_r8_paired_pilot"] = _binding(audit_path)
    registry["c3_source_binding"] = source_binding
    _atomic_json(REGISTRY, registry)

    status_permission = dict(permission)
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "city_only_r8_paired_pilot_passed_new_collection_block_preflight_required",
        "reason": "r8 G0T1/G1T1 four-action slates have strict labels and return variation. The next legal work is CPU-only preflight for one fresh collection block; collection rollout and training remain closed.",
    }
    status["stage_status"] = stages
    sources = dict(status.get("sources") or {})
    sources["experiment_registry"] = _binding(REGISTRY)
    sources["city_only_c3_r8_paired_pilot_audit"] = _binding(audit_path)
    status["sources"] = sources
    status["current_permission"] = status_permission
    status_binding = dict(status.get("c3_source_binding") or {})
    status_binding["registry_sha256"] = _sha(REGISTRY)
    status_binding["city_only_r8_paired_pilot"] = _binding(audit_path)
    status["c3_source_binding"] = status_binding
    status["one_sentence_status"] = "r8 City-only G0T1/G1T1 paired pilot passed strict labels; prepare one fresh collection block on CPU before any new rollout."
    status["next_actions"] = ["Create and verify a fresh seed2026079703/G0T1 collection-block preflight; do not start Isaac until that preflight is accepted."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    STATUS_MD.write_text(
        "# T32 Current Status\n\nr8 `RIVERMARK_CITY` seed `2026079702` completed strict G0T1/G1T1 four-action slates. This permits only CPU preflight for one fresh City-only collection block; collection rollout, C3 training, C4, C5, validation, and blind remain closed.\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({"paired_audit": _binding(audit_path), "registry_sha256": _sha(REGISTRY), "status_sha256": _sha(STATUS)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
