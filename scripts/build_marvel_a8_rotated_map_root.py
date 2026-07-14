"""Build an isolated MARVEL root with explicitly rotated maps for A8 audits.

The official MARVEL TestWorker reads PNG files from ``maps_test`` under the
current MARVEL root. This script creates a separate root whose ``maps_test``
contains rotated copies and a manifest that records the exact transform. It
does not modify the source MARVEL checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a8_rotated_map_manifest_v1"


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_required_source_tree(source_root: Path, output_root: Path) -> None:
    for dirname in ("utils", "load_model"):
        src = source_root / dirname
        if not src.exists():
            raise FileNotFoundError(f"Required MARVEL directory missing: {src}")
        shutil.copytree(src, output_root / dirname)

    for filename in (
        "parameter.py",
        "test_parameter.py",
        "test_driver.py",
        "driver.py",
        "README.md",
        "LICENSE",
        "marvel.yml",
    ):
        src = source_root / filename
        if src.exists():
            shutil.copy2(src, output_root / filename)

    (output_root / "results").mkdir(exist_ok=True)


def _map_order(source_maps: Path) -> list[Path]:
    return [path for path in source_maps.iterdir() if path.is_file() and path.suffix.lower() == ".png"]


def _selected_maps(source_maps: Path, indices: list[int], files: list[str]) -> list[tuple[int, Path]]:
    order = _map_order(source_maps)
    selected: list[tuple[int, Path]] = []
    for index in indices:
        if index < 0 or index >= len(order):
            raise IndexError(f"Map index {index} outside source maps_test size {len(order)}")
        selected.append((int(index), order[index]))

    if files:
        by_name = {path.name: (i, path) for i, path in enumerate(order)}
        for name in files:
            if name not in by_name:
                raise FileNotFoundError(f"Requested map file {name!r} not found in {source_maps}")
            selected.append(by_name[name])

    seen: set[Path] = set()
    deduped: list[tuple[int, Path]] = []
    for index, path in selected:
        if path in seen:
            continue
        deduped.append((index, path))
        seen.add(path)
    return deduped


def _rotation_id(degrees: int) -> str:
    return f"r{int(degrees) % 360:03d}"


def build_rotated_root(
    *,
    source_marvel_root: Path,
    output_root: Path,
    source_map_indices: list[int],
    source_map_files: list[str],
    rotation_degrees: int,
    source_run: str | None,
    overwrite: bool,
) -> dict[str, Any]:
    source_marvel_root = source_marvel_root.resolve()
    output_root = output_root.resolve()
    if not source_marvel_root.exists():
        raise FileNotFoundError(f"Source MARVEL root not found: {source_marvel_root}")
    if source_marvel_root == output_root:
        raise ValueError("output-root must be different from source-marvel-root")
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f"Output root already exists: {output_root}. Pass --overwrite to replace it.")
        if output_root.anchor == str(output_root) or len(output_root.parts) < 4:
            raise ValueError(f"Refusing to delete unsafe output root: {output_root}")
        shutil.rmtree(output_root)

    source_maps = source_marvel_root / "maps_test"
    if not source_maps.exists():
        raise FileNotFoundError(f"Source maps_test not found: {source_maps}")
    selected = _selected_maps(source_maps, source_map_indices, source_map_files)
    if not selected:
        raise ValueError("No maps selected. Use --source-map-indices and/or --source-map-files.")

    output_root.mkdir(parents=True, exist_ok=False)
    _copy_required_source_tree(source_marvel_root, output_root)
    out_maps = output_root / "maps_test"
    out_maps.mkdir(parents=True, exist_ok=False)

    rid = _rotation_id(rotation_degrees)
    entries: list[dict[str, Any]] = []
    for generated_index, (source_index, source_path) in enumerate(selected):
        generated_file = f"a8_{rid}_src{source_index:03d}_{source_path.stem}.png"
        generated_path = out_maps / generated_file
        with Image.open(source_path) as image:
            rotated = image.rotate(int(rotation_degrees), expand=True)
            rotated.save(generated_path)

        entry = {
            "source_map_index": int(source_index),
            "source_map_file": source_path.name,
            "source_map_path": str(source_path),
            "generated_map_index": int(generated_index),
            "generated_file": generated_file,
            "generated_path": str(generated_path),
            "rotation_id": rid,
            "rotation_degrees": int(rotation_degrees) % 360,
            "heading_transform": {
                "type": "add_degrees_mod_360",
                "degrees": int(rotation_degrees) % 360,
            },
            "inverse_descriptor_transform": {
                "type": "identity_for_official_proxy_descriptor",
                "reason": (
                    "Current official proxy descriptor uses explored/non-overlap/"
                    "distance-to-0-90/success-travel terms; this A8 smoke records "
                    "the transform explicitly and does not claim full descriptor "
                    "equivariance without downstream audit."
                ),
            },
            "source_sha256": _sha256(source_path),
            "generated_sha256": _sha256(generated_path),
        }
        entries.append(entry)

    manifest = {
        "schema": SCHEMA,
        "source_marvel_root": str(source_marvel_root),
        "output_root": str(output_root),
        "source_maps_test": str(source_maps),
        "source_run": source_run,
        "rotation_degrees": int(rotation_degrees) % 360,
        "rotation_id": rid,
        "coordinate_convention": (
            "PIL image rotation; positive degrees are counter-clockwise in image "
            "coordinates. Heading transform is recorded as add_degrees_mod_360 "
            "and must be audited against MARVEL heading conventions before any "
            "equivariance claim."
        ),
        "map_order_convention": "Source indices follow Python/OS directory iteration order used by MARVEL runner.",
        "entries": entries,
    }
    manifest_path = output_root / "a8_rotated_map_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "manifest": manifest,
        "manifest_path": str(manifest_path),
        "output_root": str(output_root),
        "generated_map_count": len(entries),
    }


def write_commands(report: dict[str, Any], output_dir: Path) -> None:
    output_root = Path(str(report["output_root"]))
    manifest_path = Path(str(report["manifest_path"]))
    smoke_dir = output_root.parent / f"{output_root.name}_tiny_smoke"
    source_run = (report.get("manifest") or {}).get("source_run")
    if not source_run:
        command = "\n".join(
            [
                "# A8 rotated root was generated, but no tiny smoke command was emitted.",
                "# Re-run build_marvel_a8_rotated_map_root.py with --source-run <existing evaluations.jsonl run>.",
                f"# Rotated MARVEL root: {output_root}",
                f"# A8 manifest: {manifest_path}",
            ]
        )
    else:
        command = (
            "& 'C:\\Users\\Administrator\\anaconda3\\envs\\env_isaaclab\\python.exe' "
            "-m scripts.run_marvel_descriptor_residual_policy_smoke "
            f"--source-run '{source_run}' "
            f"--marvel-root '{output_root}' "
            f"--a8-map-manifest '{manifest_path}' "
            f"--output-dir '{smoke_dir}' "
            "--top-k 1 --selection official_proxy_diverse "
            "--collect-map-indices 0 --eval-map-indices 0 "
            "--max-episode-step 8 --num-sim-steps 1 --same-seed-eval "
            "--record-residual-eval-transitions --record-policy-embeddings "
            "--residual-target-gating candidate_no_degrade "
            "--descriptor-target-mode official_proxy --official-param-mode benchmark_default "
            "--epochs 1 --learning-rate 0.003 --blend-alpha 0.120 "
            "--residual-alpha 0.750 --z-budget 0.250 --snd-desired 0.160 "
            "--official-kl-coef 0.1200 --residual-l2-coef 0.000200 "
            "--safe-target-loss-weight 1.400 --hidden-dim 48 "
            "--seed 260981 --collect-device cpu --train-device cpu --eval-device cpu"
        )
    (output_dir / "commands.ps1").write_text(command + "\n", encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-marvel-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--source-map-indices", nargs="*", type=int, default=[])
    parser.add_argument("--source-map-files", nargs="*", default=[])
    parser.add_argument("--rotation-degrees", type=int, default=90)
    parser.add_argument("--source-run", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    report = build_rotated_root(
        source_marvel_root=_resolve(args.source_marvel_root),
        output_root=_resolve(args.output_root),
        source_map_indices=list(args.source_map_indices),
        source_map_files=list(args.source_map_files),
        rotation_degrees=int(args.rotation_degrees),
        source_run=args.source_run,
        overwrite=bool(args.overwrite),
    )
    output_root = Path(str(report["output_root"]))
    (output_root / "a8_rotated_map_root_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_commands(report, output_root)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
