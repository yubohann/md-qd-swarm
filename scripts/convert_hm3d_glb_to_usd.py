"""Convert one locally available official HM3D GLB into a review-only USD asset.

The conversion preserves the source mesh for Isaac Sim visual inspection.  It
does not add colliders, physics, targets, navigation data, or experiment
admission.  Those are intentionally separate steps in the HM3D protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from isaaclab.app import AppLauncher


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--source-glb", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--usd-file-name", default="hm3d_scene.usd")
    parser.add_argument("--overwrite", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


ARGS = parse_args()
APP = AppLauncher(ARGS)
SIMULATION_APP = APP.app


def main() -> int:
    # Omniverse extensions must be imported only after the SimulationApp opens.
    from isaaclab.sim.converters import MeshConverter, MeshConverterCfg
    from pxr import Usd, UsdGeom

    source = ARGS.source_glb.expanduser().resolve()
    output_dir = ARGS.output_dir.expanduser().resolve()
    output = output_dir / ARGS.usd_file_name
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists() and not ARGS.overwrite:
        raise FileExistsError(f"USD already exists; use --overwrite after checking it: {output}")
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = MeshConverterCfg(
        asset_path=str(source),
        usd_dir=str(output_dir),
        usd_file_name=ARGS.usd_file_name,
        force_usd_conversion=True,
        make_instanceable=False,
        collision_props=None,
    )
    converter = MeshConverter(cfg)
    usd_path = Path(converter.usd_path).resolve()
    if usd_path != output or not usd_path.is_file():
        raise RuntimeError(f"MeshConverter did not create the requested USD: {usd_path}")
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"could not reopen generated USD: {usd_path}")
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    aligned = bbox.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
    minimum = [float(value) for value in aligned.GetMin()]
    maximum = [float(value) for value in aligned.GetMax()]
    if any(upper <= lower for lower, upper in zip(minimum, maximum, strict=True)):
        raise RuntimeError(f"generated USD has invalid bounds: {minimum} to {maximum}")
    _write_json(
        output_dir / "conversion_manifest.json",
        {
            "schema_version": "hm3d-isaac-usd-conversion-v1",
            "status": "ENGINEERING_PREVIEW_ONLY",
            "scene_id": ARGS.scene_id,
            "split": ARGS.split,
            "source_glb": str(source),
            "source_glb_sha256": _sha256(source),
            "output_usd": str(usd_path),
            "output_usd_sha256": _sha256(usd_path),
            "world_bounds_min_m": minimum,
            "world_bounds_max_m": maximum,
            "collision_added": False,
            "formal_runtime_admission": False,
            "caveat": (
                "Visual conversion only; not collision, controller, ESDF, or benchmark admission."
            ),
        },
    )
    print(json.dumps({"usd": str(usd_path), "bounds_min": minimum, "bounds_max": maximum}))
    return 0


try:
    raise SystemExit(main())
finally:
    SIMULATION_APP.close()
