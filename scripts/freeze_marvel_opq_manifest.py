"""Freeze the MARVEL O/P/Q non-experiment manifest.

This is Phase -1 from the O/P/Q plan.  It records the current filesystem,
official MARVEL interface, configs, and stop-state before any G0 or lite gate.
It does not import MARVEL workers, start Ray, train, or evaluate policies.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_manifest")
    return parser


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    item = {
        "path": str(path),
        "exists": True,
        "is_file": path.is_file(),
        "is_dir": path.is_dir(),
        "bytes": path.stat().st_size if path.is_file() else None,
        "sha256": _sha256(path) if path.is_file() else None,
    }
    return item


def _run(cmd: list[str], cwd: Path) -> dict[str, Any]:
    try:
        proc = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True, timeout=10)
    except Exception as exc:
        return {"cmd": cmd, "ok": False, "error": str(exc)}
    return {
        "cmd": cmd,
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def _constant_assignments(path: Path, names: set[str]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    if not path.is_file():
        return values
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(path))
    except SyntaxError:
        return values
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        try:
            value = ast.literal_eval(node.value)
        except Exception:
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in names:
                values[target.id] = value
    return values


def _maps_manifest(marvel_root: Path) -> dict[str, Any]:
    rows = {}
    for name in ("maps_train", "maps_test", "maps_medium"):
        path = marvel_root / name
        files = sorted(path.glob("*.png")) if path.is_dir() else []
        rows[name] = {
            "path": str(path),
            "exists": path.is_dir(),
            "png_count": len(files),
            "examples": [file.name for file in files[:10]],
            "all_files_sha256": hashlib.sha256("\n".join(file.name for file in files).encode("utf-8")).hexdigest()
            if files
            else "",
        }
    return rows


def _config_manifest(root: Path) -> dict[str, Any]:
    config_dir = root / "configs" / "algorithms"
    names = [
        "marvel_descriptor_grounding.yaml",
        "marvel_o_lite_pointer_adapter.yaml",
        "marvel_p_lite_sequence_recovery.yaml",
        "marvel_q_lite_role_adapter.yaml",
        "map_elites.yaml",
        "cma_me.yaml",
        "nsga2.yaml",
        "sa_rvea.yaml",
        "age_moea2.yaml",
    ]
    return {name: _file_manifest(config_dir / name) for name in names}


def _frozen_split_file(root: Path) -> Path:
    return root / "paper_notes" / "marvel_opq_20260626_splits" / "marvel_opq_frozen_splits.json"


def _python_package_available(name: str) -> bool:
    try:
        __import__(name)
    except Exception:
        return False
    return True


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    marvel_root = Path(args.marvel_root)
    if not marvel_root.is_absolute():
        marvel_root = root / marvel_root
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    official_files = {
        "model.py": _file_manifest(marvel_root / "utils" / "model.py"),
        "test_worker.py": _file_manifest(marvel_root / "utils" / "test_worker.py"),
        "driver.py": _file_manifest(marvel_root / "driver.py"),
        "test_driver.py": _file_manifest(marvel_root / "test_driver.py"),
        "parameter.py": _file_manifest(marvel_root / "parameter.py"),
        "test_parameter.py": _file_manifest(marvel_root / "test_parameter.py"),
        "checkpoint.pth": _file_manifest(marvel_root / "load_model" / "MARVEL" / "checkpoint.pth"),
    }
    parameter_names = {
        "N_AGENTS",
        "NODE_DIM",
        "EMBEDDING_DIM",
        "NUM_ANGLES_BIN",
        "NUM_HEADING_CANDIDATES",
        "MAX_EPISODE_STEP",
        "BATCH_SIZE",
        "USE_GPU",
        "USE_GPU_GLOBAL",
        "NUM_META_AGENT",
        "TRAIN_ALGO",
    }
    official_parameters = {}
    official_parameters.update(_constant_assignments(marvel_root / "parameter.py", parameter_names))
    official_parameters.update({f"test_{k}": v for k, v in _constant_assignments(marvel_root / "test_parameter.py", parameter_names).items()})

    git_root = _run(["git", "rev-parse", "--show-toplevel"], root)
    git_status = _run(["git", "status", "--short"], root)
    git_head = _run(["git", "rev-parse", "HEAD"], root)
    env_manifest = {
        "schema": "md_qd_swarm_marvel_opq_environment_manifest_v1",
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "cwd": str(root),
        "torch_available": _python_package_available("torch"),
        "cuda_available": False,
        "ray_available": _python_package_available("ray"),
        "git_root": git_root,
        "git_head": git_head,
        "git_status_short": git_status,
        "experiments_started": False,
        "training_started": False,
        "official_rollouts_started": False,
    }
    if env_manifest["torch_available"]:
        import torch  # type: ignore

        env_manifest["torch_version"] = getattr(torch, "__version__", "")
        env_manifest["cuda_available"] = bool(torch.cuda.is_available())

    official_manifest = {
        "schema": "md_qd_swarm_marvel_opq_official_file_manifest_v1",
        "marvel_root": str(marvel_root),
        "official_files": official_files,
        "maps": _maps_manifest(marvel_root),
        "official_parameters": official_parameters,
    }
    config_manifest = {
        "schema": "md_qd_swarm_marvel_opq_config_manifest_v1",
        "configs": _config_manifest(root),
    }
    split_manifest = {
        "schema": "md_qd_swarm_marvel_opq_dataset_split_manifest_v1",
        "split_by_original_map_id": True,
        "maps_train_exists": official_manifest["maps"]["maps_train"]["exists"],
        "maps_test_exists": official_manifest["maps"]["maps_test"]["exists"],
        "maps_test_count": official_manifest["maps"]["maps_test"]["png_count"],
        "official_test_maps_source": str(marvel_root / "maps_test"),
        "frozen_split_manifest": _file_manifest(_frozen_split_file(root)),
        "rotation_robustness_reported_separately": True,
        "boundary": (
            "maps_train is absent in this checkout. Use the frozen OPQ split manifest "
            "from maps_medium/maps_test before any training; this manifest does not "
            "authorize training or evaluation."
        ),
    }
    stop_state = {
        "experiments_running": False,
        "official_scaleup_allowed": False,
        "b80_b120_b160_allowed": False,
        "paper_claim_allowed": False,
        "next_action": "G0 descriptor grounding audit only after explicit experiment/data authorization.",
        "hard_blockers_before_training": [
            "G0 descriptor grounding must pass.",
            "official alignment gate must pass.",
            "Python environment with torch must be selected for neural interface smoke tests.",
            "Frozen train/dev/heldout/official_test split must remain unchanged and pass original-map-id leakage audit.",
        ],
    }
    files = {
        "environment_manifest.json": env_manifest,
        "official_file_manifest.json": official_manifest,
        "config_manifest.json": config_manifest,
        "dataset_split_manifest.json": split_manifest,
    }
    for filename, payload in files.items():
        (output_dir / filename).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    stop_lines = [
        "# MARVEL OPQ Stop State",
        "",
        f"experiments_running = `{stop_state['experiments_running']}`",
        f"official_scaleup_allowed = `{stop_state['official_scaleup_allowed']}`",
        f"b80_b120_b160_allowed = `{stop_state['b80_b120_b160_allowed']}`",
        f"paper_claim_allowed = `{stop_state['paper_claim_allowed']}`",
        "",
        "## Next Action",
        "",
        str(stop_state["next_action"]),
        "",
        "## Hard Blockers Before Training",
        "",
    ]
    for item in stop_state["hard_blockers_before_training"]:
        stop_lines.append(f"- {item}")
    (output_dir / "stop_state.md").write_text("\n".join(stop_lines) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "maps_test_count": split_manifest["maps_test_count"], "torch_available": env_manifest["torch_available"]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
