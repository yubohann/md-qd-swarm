"""Build and verify a fail-closed City target adapter for the active E8g executor.

The City density generator predates the strict active E8g public/hidden target
schemas.  This adapter preserves the generated target order in an evaluator-only
manifest while exposing only deterministic opaque target IDs to the public
executor manifest.  It never changes source coordinates or generates targets.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.e8g_active_helpers import normalize_evaluator_hidden_targets


PUBLIC_SCHEMA = "md_qd_swarm_t32_rivermark_layout_public_target_manifest_v1"
HIDDEN_SCHEMA = "md_qd_swarm_t32_rivermark_layout_hidden_target_manifest_v1"
SOURCE_PUBLIC_SCHEMA = "md_qd_swarm_s4_s5_e10_city_public_target_density_manifest_v1"
SOURCE_HIDDEN_SCHEMA = "md_qd_swarm_s4_s5_e10_city_evaluator_hidden_target_density_manifest_v1"
SCHEMA = "md_qd_swarm_t32_rivermark_city_e8g_target_adapter_v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {"path": str(resolved), "sha256": _sha256(resolved), "size_bytes": resolved.stat().st_size}


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _atomic_write_new(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable adapter artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=True, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _finite_xyz(raw_targets: Any) -> list[list[float]]:
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ValueError("source hidden manifest targets must be a nonempty list")
    targets: list[list[float]] = []
    for index, row in enumerate(raw_targets):
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError(f"source hidden target[{index}] must be an xyz list")
        xyz: list[float] = []
        for axis, value in enumerate(row):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"source hidden target[{index}][{axis}] must be finite numeric")
            xyz.append(float(value))
        targets.append(xyz)
    return targets


def _target_ids(*, layout_id: str, geometry_owner: str, base_seed: int, count: int) -> list[str]:
    prefix = f"{SCHEMA}|{layout_id}|{geometry_owner}|{base_seed}"
    return [hashlib.sha256(f"{prefix}|{index}".encode("ascii")).hexdigest()[:20] for index in range(count)]


def _validate_source(
    *,
    public: dict[str, Any],
    hidden: dict[str, Any],
    layout_id: str,
    geometry_owner: str,
    base_seed: int,
) -> list[list[float]]:
    errors: list[str] = []
    if public.get("schema") != SOURCE_PUBLIC_SCHEMA:
        errors.append("source public schema mismatch")
    if hidden.get("schema") != SOURCE_HIDDEN_SCHEMA:
        errors.append("source hidden schema mismatch")
    if public.get("policy_may_load_this_file") is not True or public.get("target_coordinates_available_to_policy") is not False:
        errors.append("source public leakage contract failed")
    if "targets" in public:
        errors.append("source public contains target coordinates")
    if hidden.get("policy_may_load_this_file") is not False or hidden.get("planner_may_load_this_file") is not False:
        errors.append("source hidden leakage contract failed")
    if int(public.get("target_density_seed", -1)) != base_seed or int(hidden.get("target_density_seed", -1)) != base_seed:
        errors.append("source target-density seed differs from requested base seed")
    if geometry_owner not in {"G0", "G1"} or layout_id != "RIVERMARK_CITY":
        errors.append("adapter accepts only the authorized City G0/G1 recovery context")
    targets = _finite_xyz(hidden.get("targets"))
    if int(public.get("target_count", -1)) != len(targets) or int(hidden.get("target_count", -1)) != len(targets):
        errors.append("source target count differs between public and hidden manifests")
    if len(targets) != 32:
        errors.append("City recovery target count must remain 32")
    if errors:
        raise ValueError("; ".join(errors))
    return targets


def build(
    *,
    source_public: Path,
    source_hidden: Path,
    city_usd: Path,
    city_scene_manifest: Path,
    layout_id: str,
    geometry_owner: str,
    base_seed: int,
    output_dir: Path,
) -> dict[str, Any]:
    source_public = source_public.resolve()
    source_hidden = source_hidden.resolve()
    city_usd = city_usd.resolve()
    city_scene_manifest = city_scene_manifest.resolve()
    output_dir = output_dir.resolve()
    if not city_usd.is_file() or not city_scene_manifest.is_file():
        raise ValueError("City USD and City scene manifest must exist")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"adapter output directory is not empty: {output_dir}")

    public_source = _read_json(source_public)
    hidden_source = _read_json(source_hidden)
    targets = _validate_source(
        public=public_source,
        hidden=hidden_source,
        layout_id=layout_id,
        geometry_owner=geometry_owner,
        base_seed=base_seed,
    )
    target_ids = _target_ids(
        layout_id=layout_id,
        geometry_owner=geometry_owner,
        base_seed=base_seed,
        count=len(targets),
    )
    if len(set(target_ids)) != len(target_ids):
        raise ValueError("opaque target IDs must be unique")

    public_path = output_dir / "rivermark_city_e8g_public_manifest.json"
    hidden_path = output_dir / "rivermark_city_e8g_hidden_manifest.json"
    binding_path = output_dir / "rivermark_city_e8g_target_adapter_binding.json"
    layout_hash = _sha256(city_scene_manifest)
    executor_public = {
        "agent_count": int(public_source.get("agent_count", -1)),
        "base_seed": int(base_seed),
        "drone_starts": public_source.get("drone_starts"),
        "formal_scoring_volume_m": public_source.get("formal_scoring_volume_m"),
        "geometry_owner": geometry_owner,
        "layout_hash": layout_hash,
        "layout_id": layout_id,
        "manifest_id": f"rivermark_city_seed{base_seed}_{geometry_owner.lower()}_e8g_adapter",
        "policy_loadable": True,
        "runtime_manifest_role": "public_live_policy_planner_input",
        "runtime_overlay_not_applied": True,
        "schema": PUBLIC_SCHEMA,
        "seed": int(base_seed),
        "target_coordinates_present": False,
        "target_count": len(targets),
        "target_ids": target_ids,
        "usd_path": str(city_usd),
        "usd_sha256": _sha256(city_usd),
    }
    executor_hidden = {
        "audit_only": True,
        "base_seed": int(base_seed),
        "geometry_owner": geometry_owner,
        "layout_hash": layout_hash,
        "layout_id": layout_id,
        "policy_loadable": False,
        "schema": HIDDEN_SCHEMA,
        "targets": [
            {"target_id": target_id, "xyz_m": xyz}
            for target_id, xyz in zip(target_ids, targets, strict=True)
        ],
    }
    normalize_evaluator_hidden_targets(
        executor_hidden,
        expected_target_ids=target_ids,
        expected_layout_id=layout_id,
        expected_geometry_owner=geometry_owner,
    )
    _atomic_write_new(public_path, executor_public)
    _atomic_write_new(hidden_path, executor_hidden)
    binding = {
        "schema": SCHEMA,
        "created_utc": _utc_now(),
        "claim_boundary": (
            "Schema and lineage adapter only. It preserves a fixed City target set and does not "
            "start Isaac, establish target discovery, C3, RL, QD, validation, or blind evidence."
        ),
        "isaac_started": False,
        "layout_id": layout_id,
        "geometry_owner": geometry_owner,
        "base_seed": int(base_seed),
        "source_public_manifest": _binding(source_public),
        "source_hidden_manifest_evaluator_only": _binding(source_hidden),
        "city_usd": _binding(city_usd),
        "city_scene_manifest": _binding(city_scene_manifest),
        "executor_public_manifest": _binding(public_path),
        "executor_hidden_manifest_evaluator_only": _binding(hidden_path),
        "source_target_coordinate_order_sha256": _canonical_sha256(targets),
        "target_id_derivation": "sha256(adapter_schema|layout_id|geometry_owner|base_seed|source_target_index)[:20]",
        "checks": {
            "target_count_32": len(targets) == 32,
            "source_coordinates_preserved_in_order": True,
            "public_has_no_target_coordinates": "targets" not in executor_public,
            "hidden_is_evaluator_only": executor_hidden["policy_loadable"] is False,
            "active_hidden_normalizer_passed": True,
            "city_usd_bound": True,
        },
        "gate_status": "pass_rivermark_city_e8g_target_adapter",
    }
    _atomic_write_new(binding_path, binding)
    return binding


def verify(binding_path: Path) -> dict[str, Any]:
    binding_path = binding_path.resolve()
    binding = _read_json(binding_path)
    errors: list[str] = []
    if binding.get("schema") != SCHEMA:
        errors.append("adapter binding schema mismatch")
    bindings: dict[str, Path] = {}
    for role in (
        "source_public_manifest",
        "source_hidden_manifest_evaluator_only",
        "city_usd",
        "city_scene_manifest",
        "executor_public_manifest",
        "executor_hidden_manifest_evaluator_only",
    ):
        raw = dict(binding.get(role) or {})
        candidate = Path(str(raw.get("path") or ""))
        if not candidate.is_file() or str(raw.get("sha256") or "") != _sha256(candidate):
            errors.append(f"{role} binding is missing or stale")
        else:
            bindings[role] = candidate
    if not errors:
        source_public = _read_json(bindings["source_public_manifest"])
        source_hidden = _read_json(bindings["source_hidden_manifest_evaluator_only"])
        executor_public = _read_json(bindings["executor_public_manifest"])
        executor_hidden = _read_json(bindings["executor_hidden_manifest_evaluator_only"])
        try:
            source_targets = _validate_source(
                public=source_public,
                hidden=source_hidden,
                layout_id=str(binding.get("layout_id") or ""),
                geometry_owner=str(binding.get("geometry_owner") or ""),
                base_seed=int(binding.get("base_seed", -1)),
            )
            target_ids = _target_ids(
                layout_id=str(binding.get("layout_id") or ""),
                geometry_owner=str(binding.get("geometry_owner") or ""),
                base_seed=int(binding.get("base_seed", -1)),
                count=len(source_targets),
            )
            normalized = normalize_evaluator_hidden_targets(
                executor_hidden,
                expected_target_ids=[str(value) for value in list(executor_public.get("target_ids") or [])],
                expected_layout_id=str(executor_public.get("layout_id") or ""),
                expected_geometry_owner=str(executor_public.get("geometry_owner") or ""),
            )
            if list(executor_public.get("target_ids") or []) != target_ids:
                errors.append("executor public target IDs do not match deterministic derivation")
            if [list(point) for point in normalized] != source_targets:
                errors.append("executor hidden coordinates differ from source target order")
            if executor_public.get("schema") != PUBLIC_SCHEMA or "targets" in executor_public:
                errors.append("executor public manifest contract failed")
            if int(executor_public.get("target_count", -1)) != 32 or len(normalized) != 32:
                errors.append("executor target count is not 32")
            if str(executor_public.get("usd_sha256") or "") != _sha256(bindings["city_usd"]):
                errors.append("executor public USD binding is stale")
            if str(executor_public.get("layout_hash") or "") != _sha256(bindings["city_scene_manifest"]):
                errors.append("executor public layout hash is stale")
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))
    result = {
        "schema": f"{SCHEMA}_verification_v1",
        "created_utc": _utc_now(),
        "binding": _binding(binding_path),
        "checks": {
            "all_file_bindings_current": not any("binding is missing or stale" in item for item in errors),
            "active_e8g_schema": not any("normalizer" in item or "contract failed" in item for item in errors),
            "source_coordinate_order_preserved": not any("coordinates differ" in item for item in errors),
            "public_hidden_separation": not any("public manifest contract" in item for item in errors),
            "city_scene_bound": not any("USD binding" in item or "layout hash" in item for item in errors),
        },
        "errors": errors,
        "passed": not errors,
        "gate_status": "pass_rivermark_city_e8g_target_adapter" if not errors else "fail_rivermark_city_e8g_target_adapter",
        "isaac_started": False,
        "claim_boundary": "CPU-only adapter verification; no Isaac rollout or scientific outcome.",
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser("build")
    build_parser.add_argument("--source-public", type=Path, required=True)
    build_parser.add_argument("--source-hidden", type=Path, required=True)
    build_parser.add_argument("--city-usd", type=Path, required=True)
    build_parser.add_argument("--city-scene-manifest", type=Path, required=True)
    build_parser.add_argument("--layout-id", default="RIVERMARK_CITY")
    build_parser.add_argument("--geometry-owner", choices=("G0", "G1"), required=True)
    build_parser.add_argument("--base-seed", type=int, required=True)
    build_parser.add_argument("--output-dir", type=Path, required=True)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--binding", type=Path, required=True)
    verify_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        result = build(
            source_public=args.source_public,
            source_hidden=args.source_hidden,
            city_usd=args.city_usd,
            city_scene_manifest=args.city_scene_manifest,
            layout_id=str(args.layout_id),
            geometry_owner=str(args.geometry_owner),
            base_seed=int(args.base_seed),
            output_dir=args.output_dir,
        )
        print(json.dumps({"gate_status": result["gate_status"], "output_dir": str(args.output_dir.resolve())}, indent=2))
        return 0
    result = verify(args.binding)
    _atomic_write_new(args.output.resolve(), result)
    print(json.dumps({"gate_status": result["gate_status"], "output": str(args.output.resolve()), "errors": result["errors"]}, indent=2))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
