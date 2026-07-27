#!/usr/bin/env python3
"""Fail-closed native audit for the packaged CF2X USD layer closure."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from md_qd_swarm.experiment_runtime import canonical_sha256, write_json_atomic

_SCHEMA = "md-qd-swarm.native-cf2x-asset-closure-audit.v1"
_REQUIRED_SUBLAYER = Path("configuration") / "cf2x_robot_schema.usd"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    return parser


def _failure_payload(robot_asset: Path, error: Exception) -> dict[str, Any]:
    base = {
        "schema": _SCHEMA,
        "formal": False,
        "benchmark_admission": "not-admitted",
        "robot_asset_path": str(robot_asset),
        "closure_loaded": False,
        "error_type": type(error).__name__,
        "error": str(error),
    }
    return {**base, "audit_sha256": canonical_sha256(base)}


def _artifact_status(path: Path) -> tuple[int, str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return 1, f"native asset worker produced no readable artifact: {error}"
    if not isinstance(payload, Mapping) or payload.get("schema") != _SCHEMA:
        return 1, "native asset worker artifact has the wrong schema"
    if payload.get("closure_loaded") is not True:
        return 1, str(payload.get("error", "native asset worker reported failure"))
    if not isinstance(payload.get("audit_sha256"), str):
        return 1, "native asset worker artifact lacks its identity hash"
    return 0, ""


def _run_supervised(raw_argv: Sequence[str], output: Path) -> int:
    worker_argv = [argument for argument in raw_argv if argument != "--_worker"]
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), *worker_argv, "--_worker"],
        check=False,
    )
    artifact_code, artifact_error = _artifact_status(output)
    if completed.returncode != 0 or artifact_code != 0:
        print(
            json.dumps(
                {
                    "status": "failed",
                    "worker_exit_code": completed.returncode,
                    "error": artifact_error or "native asset worker exited non-zero",
                }
            ),
            flush=True,
        )
        return 1
    payload = json.loads(output.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "status": "closure-loaded",
                "formal": False,
                "audit_sha256": payload["audit_sha256"],
            }
        ),
        flush=True,
    )
    return 0


def _audit(robot_asset: Path, output: Path) -> None:
    from md_qd_swarm.citylite_adapter import activate_local_isaaclab_source

    if robot_asset.name != "robot_asset.usd" or not robot_asset.is_file():
        raise ValueError("audit requires an existing packaged robot_asset.usd")
    dependency = robot_asset.parent / _REQUIRED_SUBLAYER
    if not dependency.is_file():
        raise FileNotFoundError("packaged CF2X schema sublayer is missing")

    activate_local_isaaclab_source()
    from isaaclab.app import AppLauncher

    app = AppLauncher({"headless": True, "enable_cameras": False}).app
    try:
        from pxr import Sdf, Usd

        root_layer = Sdf.Layer.FindOrOpen(str(robot_asset))
        if root_layer is None:
            raise RuntimeError("Isaac USD resolver could not open robot_asset.usd")
        declared_sublayers = tuple(str(value) for value in root_layer.subLayerPaths)
        required_relative = _REQUIRED_SUBLAYER.as_posix()
        if required_relative not in declared_sublayers:
            raise ValueError("CF2X root USD does not declare the expected schema sublayer")
        stage = Usd.Stage.Open(root_layer)
        if stage is None:
            raise RuntimeError("Isaac USD resolver could not compose the CF2X stage")
        loaded_layers = tuple(
            Path(layer.realPath).resolve() for layer in stage.GetLayerStack() if layer.realPath
        )
        if dependency.resolve() not in loaded_layers:
            raise RuntimeError("CF2X schema sublayer was not loaded into the composed stage")
        body_prims = [prim for prim in stage.TraverseAll() if prim.GetName() == "body"]
        if not body_prims:
            raise RuntimeError("composed CF2X stage lacks a body prim")
        base = {
            "schema": _SCHEMA,
            "formal": False,
            "benchmark_admission": "not-admitted",
            "robot_asset_path": str(robot_asset.resolve()),
            "robot_asset_sha256": _sha256(robot_asset),
            "required_relative_sublayer": required_relative,
            "dependency_path": str(dependency.resolve()),
            "dependency_sha256": _sha256(dependency),
            "declared_sublayers": list(declared_sublayers),
            "loaded_layer_paths": [str(path) for path in loaded_layers],
            "body_prims": [
                {
                    "path": body.GetPath().pathString,
                    "type_name": str(body.GetTypeName()),
                    "applied_schemas": sorted(str(value) for value in body.GetAppliedSchemas()),
                }
                for body in body_prims
            ],
            "root_prim_paths": sorted(
                child.GetPath().pathString for child in stage.GetPseudoRoot().GetChildren()
            ),
            "closure_loaded": True,
        }
        write_json_atomic(output, {**base, "audit_sha256": canonical_sha256(base)})
    except Exception as error:
        write_json_atomic(output, _failure_payload(robot_asset, error))
        raise
    finally:
        app.close()


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = _parser().parse_args(raw_argv)
    robot_asset = args.robot_asset.resolve()
    output = args.output.resolve()
    if not args._worker:
        return _run_supervised(raw_argv, output)
    _audit(robot_asset, output)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
