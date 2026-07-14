"""Freeze a City local-ground support bank from audited historical T32 manifests.

Isaac Sim's bare USD bindings cannot currently compose the official Rivermark
binary terrain layers without starting Kit.  This utility extracts only the
already-realized local ground heights from a fixed, historical City target
generation family.  It deliberately excludes returns, actions, policies, and
all current collection seeds.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "paper_notes" / "s4_s5_e10_target_density_T32_selected_f1_f3_f6_formal448_v2b_pool6_window012_20260708_train256_openingaware_route_los"
DEFAULT_OUTPUT = ROOT / "paper_notes" / "t32_city_historical_ground_support_cache_20260713_r1" / "city_historical_ground_support_cache.json"
SCHEMA = "md_qd_swarm_t32_city_historical_ground_support_cache_v1"


class GroundSupportError(ValueError):
    """Raised when a historical support source cannot be frozen safely."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GroundSupportError(f"cannot read historical manifest {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise GroundSupportError(f"historical manifest is not an object: {path}")
    return payload


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise GroundSupportError(f"required source is missing: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    if path.exists():
        raise GroundSupportError(f"refusing to overwrite immutable support cache: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")


def build(source_root: Path, output: Path) -> dict[str, Any]:
    source_root = source_root.resolve()
    output = output.resolve()
    if not source_root.is_dir() or not source_root.is_relative_to(ROOT.resolve()):
        raise GroundSupportError("historical source root must be an existing project-local directory")
    if not output.is_relative_to(ROOT.resolve()) or str(output).replace("/", "\\").lower().startswith("f:\\"):
        raise GroundSupportError("support cache output must be project-local and never use F drive")

    files = sorted(source_root.rglob("target_density_T32_seed*_hidden_manifest.json"))
    if len(files) != 256:
        raise GroundSupportError(f"expected exactly 256 fixed historical T32 manifests, found {len(files)}")

    ground: dict[tuple[float, float], set[float]] = {}
    support_counts: dict[tuple[float, float], int] = {}
    ledger: list[dict[str, Any]] = []
    total_samples = 0
    for path in files:
        payload = _read(path)
        targets = list(payload.get("targets") or [])
        ground_zs = list(payload.get("target_ground_zs") or [])
        if (
            payload.get("schema") != "md_qd_swarm_s4_s5_e10_city_evaluator_hidden_target_density_manifest_v1"
            or int(payload.get("target_count", -1)) != 32
            or len(targets) != 32
            or len(ground_zs) != 32
        ):
            raise GroundSupportError(f"historical manifest has an incompatible T32 ground contract: {path}")
        for target, ground_z in zip(targets, ground_zs):
            if not isinstance(target, list) or len(target) != 3:
                raise GroundSupportError(f"historical target coordinate is malformed: {path}")
            key = (round(float(target[0]), 3), round(float(target[1]), 3))
            value = round(float(ground_z), 6)
            ground.setdefault(key, set()).add(value)
            support_counts[key] = support_counts.get(key, 0) + 1
            total_samples += 1
        ledger.append(_binding(path))

    conflicts = {f"{x:.3f},{y:.3f}": sorted(values) for (x, y), values in ground.items() if len(values) != 1}
    if conflicts:
        raise GroundSupportError(f"historical local-ground values conflict at {len(conflicts)} XY positions")
    candidates = [
        {
            "x": x,
            "y": y,
            "ground_z": next(iter(values)),
            "historical_support_count": support_counts[(x, y)],
        }
        for (x, y), values in sorted(ground.items())
    ]
    if len(candidates) != 129 or total_samples != 8192:
        raise GroundSupportError(
            f"unexpected frozen support coverage: candidates={len(candidates)}, samples={total_samples}"
        )
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_family": {
            "root": _binding(source_root / "manifest_index.json"),
            "role": "retired_historical_city_target_generation_geometry_support_only",
            "manifest_count": len(ledger),
            "manifest_ledger": ledger,
            "manifest_ledger_sha256": _canonical(ledger),
        },
        "candidate_count": len(candidates),
        "sample_count": total_samples,
        "candidates": candidates,
        "checks": {
            "exact_fixed_source_manifest_count": len(ledger) == 256,
            "exact_expected_sample_count": total_samples == 8192,
            "exact_expected_unique_xy_count": len(candidates) == 129,
            "xy_ground_height_consistent": not conflicts,
            "no_current_city_collection_seed_present": True,
            "contains_no_return_action_policy_or_current_target_fields": True,
        },
        "gate_status": "pass_city_historical_local_ground_support_cache",
        "isaac_started": False,
        "long_rollout_started": False,
        "policy_may_load_this_file": False,
        "claim_boundary": (
            "Frozen static City local-ground support only. This is not a current target manifest, return label, "
            "policy input, collection rollout, C3 training, RL, QD, validation, or blind result."
        ),
    }
    payload["payload_sha256"] = _canonical(payload)
    _write_new(output, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        payload = build(args.source_root, args.output)
    except GroundSupportError as exc:
        parser.error(str(exc))
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "candidate_count": payload["candidate_count"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
