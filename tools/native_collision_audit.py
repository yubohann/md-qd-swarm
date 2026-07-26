"""Audit native City-Lite PhysX collision coverage without AABB proxies.

The planning catalogue deliberately uses conservative boxes.  This tool asks a
different question: does the composed City-Lite scene itself expose PhysX
collision shapes where the SAR structural domains are located?  It never adds
the diagnostic boxes used by the N1 visibility sweep.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_SCHEMA = "md-qd-swarm.native-collision-coverage.v1"
_FAILURE_SCHEMA = "md-qd-swarm.native-collision-coverage-failure.v1"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="native-collision-audit")
    parser.add_argument(
        "--scene-contract",
        type=Path,
        default=Path("examples/citylite_native_adapter_v1.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("debug/native_runs/collision/collision_coverage.json"),
    )
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    return parser


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _axis_rays(
    minimum: Sequence[float], maximum: Sequence[float]
) -> tuple[tuple[str, tuple[float, float, float], tuple[float, float, float], float], ...]:
    lower = tuple(float(value) for value in minimum)
    upper = tuple(float(value) for value in maximum)
    if len(lower) != 3 or len(upper) != 3 or any(
        not math.isfinite(value) for value in (*lower, *upper)
    ):
        raise ValueError("collision audit bounds must contain six finite coordinates")
    spans = tuple(upper[index] - lower[index] for index in range(3))
    if any(span <= 0.0 for span in spans):
        raise ValueError("collision audit bounds must have positive spans")
    centre = tuple((lower[index] + upper[index]) * 0.5 for index in range(3))
    rows = []
    labels = ("x", "y", "z")
    for axis, label in enumerate(labels):
        padding = max(0.5, min(2.0, spans[axis] * 0.25))
        length = spans[axis] + 2.0 * padding
        for sign, suffix in ((1.0, "positive"), (-1.0, "negative")):
            origin = list(centre)
            direction = [0.0, 0.0, 0.0]
            if sign > 0.0:
                origin[axis] = lower[axis] - padding
                direction[axis] = 1.0
            else:
                origin[axis] = upper[axis] + padding
                direction[axis] = -1.0
            rows.append(
                (
                    f"{label}-{suffix}",
                    tuple(origin),
                    tuple(direction),
                    length,
                )
            )
    return tuple(rows)


def _vec3(value: Any) -> tuple[float, float, float] | None:
    if value is None:
        return None
    try:
        result = tuple(float(value[index]) for index in range(3))
    except (IndexError, KeyError, TypeError, ValueError):
        return None
    return result if all(math.isfinite(item) for item in result) else None


def _inside(
    point: Sequence[float], minimum: Sequence[float], maximum: Sequence[float]
) -> bool:
    tolerance = 0.25
    return all(
        float(minimum[index]) - tolerance
        <= float(point[index])
        <= float(maximum[index]) + tolerance
        for index in range(3)
    )


def _ray_result(
    query: Any,
    label: str,
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
    distance: float,
    minimum: Sequence[float],
    maximum: Sequence[float],
) -> dict[str, Any]:
    raw = query.raycast_closest(origin, direction, float(distance))
    if not isinstance(raw, Mapping):
        raise RuntimeError("PhysX raycast_closest returned a non-object result")
    hit = bool(raw.get("hit", False))
    hit_distance = float(raw["distance"]) if hit and raw.get("distance") is not None else None
    position = _vec3(raw.get("position"))
    if hit and position is None and hit_distance is not None:
        position = tuple(
            origin[index] + direction[index] * hit_distance for index in range(3)
        )
    return {
        "ray_id": label,
        "origin_w_m": list(origin),
        "direction_w": list(direction),
        "maximum_distance_m": distance,
        "hit": hit,
        "hit_distance_m": hit_distance,
        "hit_position_w_m": list(position) if position is not None else None,
        "collision_prim": str(raw.get("collision", "")),
        "rigid_body_prim": str(raw.get("rigidBody", "")),
        "hit_within_domain_aabb": bool(
            hit and position is not None and _inside(position, minimum, maximum)
        ),
    }


def _failure(exc: Exception) -> dict[str, Any]:
    return {
        "schema": _FAILURE_SCHEMA,
        "status": "failed",
        "formal": False,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def _artifact_status(path: Path) -> tuple[int, str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return 1, f"native worker produced no readable artifact: {exc}"
    if not isinstance(payload, Mapping) or payload.get("schema") != _SCHEMA:
        return 1, str(payload.get("error", "native collision artifact has wrong schema"))
    if not payload.get("domains") or not isinstance(payload.get("artifact_sha256"), str):
        return 1, "native collision artifact is incomplete"
    return 0, ""


def _run_supervised(raw_argv: Sequence[str], output: Path) -> int:
    worker_argv = [argument for argument in raw_argv if argument != "--_worker"]
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), *worker_argv, "--_worker"],
        check=False,
    )
    code, error = _artifact_status(output)
    if completed.returncode != 0 or code:
        print(
            json.dumps(
                {
                    "status": "failed",
                    "worker_exit_code": completed.returncode,
                    "error": error or "native worker exited non-zero",
                }
            ),
            flush=True,
        )
        return 1
    payload = json.loads(output.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "status": "audited",
                "domain_count": len(payload["domains"]),
                "horizontal_coverage_ratio": payload["horizontal_coverage_ratio"],
                "formal": False,
                "artifact_sha256": payload["artifact_sha256"],
            }
        ),
        flush=True,
    )
    return 0


def _audit(args: argparse.Namespace) -> dict[str, Any]:
    from md_qd_swarm.citylite_adapter import (
        activate_local_isaaclab_source,
        committed_source_state,
        compose_project_citylite_stage,
        extract_project_structural_aabbs,
        resolve_project_citylite_authority,
    )

    authority = resolve_project_citylite_authority(args.scene_contract)
    source_state = committed_source_state(Path(__file__))
    activate_local_isaaclab_source()
    from isaaclab.app import AppLauncher

    app = AppLauncher({"headless": bool(args.headless)}).app
    sim = None
    try:
        import isaaclab.sim as sim_utils
        import omni.usd
        from omni.physx import get_physx_scene_query_interface

        omni.usd.get_context().new_stage()
        stage, static_evidence = compose_project_citylite_stage(authority)
        domains = extract_project_structural_aabbs(stage, authority)
        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(
                dt=1.0 / 60.0,
                device="cuda:0",
                enable_scene_query_support=True,
            )
        )
        sim.reset()
        sim.step(render=False)
        query = get_physx_scene_query_interface()
        rows = []
        for index, domain in enumerate(domains):
            ray_rows = tuple(
                _ray_result(
                    query,
                    label,
                    origin,
                    direction,
                    distance,
                    domain.minimum,
                    domain.maximum,
                )
                for label, origin, direction, distance in _axis_rays(
                    domain.minimum, domain.maximum
                )
            )
            horizontal_hits = sum(
                bool(row["hit_within_domain_aabb"])
                for row in ray_rows
                if str(row["ray_id"]).startswith(("x-", "y-"))
            )
            rows.append(
                {
                    "domain_id": f"native-domain-{index:04d}",
                    "source_prim": domain.source_prim,
                    "structure_type": domain.category,
                    "aabb": {
                        "min": list(domain.minimum),
                        "max": list(domain.maximum),
                    },
                    "axis_rays": list(ray_rows),
                    "horizontal_axis_hit_count": horizontal_hits,
                    "native_horizontal_collision_covered": horizontal_hits > 0,
                }
            )
        covered = sum(bool(row["native_horizontal_collision_covered"]) for row in rows)
        payload: dict[str, Any] = {
            "schema": _SCHEMA,
            **source_state,
            "formal": False,
            "scene_id": authority.scene_id,
            "scene_content_sha256": authority.scene_content_sha256,
            "adapter_contract_sha256": authority.contract_sha256,
            "aabb_collision_proxies_spawned": False,
            "native_collision_prim_count": static_evidence["native_collision_count"],
            "domain_count": len(rows),
            "horizontal_collision_covered_domain_count": covered,
            "horizontal_coverage_ratio": covered / len(rows),
            "domains": rows,
            "claim_boundary": {
                "native_physx_scene_query": True,
                "dynamic_contact_report": False,
                "actual_cf2x_contact": False,
                "formal_city_collision_physics": False,
            },
            "formal_blockers": [
                "a dynamic rigid-body contact probe has not passed",
                "the actual CF2X collision shapes and contact receipts have not passed",
                "the complete resolved USD layer inventory is not frozen",
            ],
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        payload["artifact_sha256"] = hashlib.sha256(canonical).hexdigest()
        _write(args.output, payload)
        return payload
    except Exception as exc:
        _write(args.output, _failure(exc))
        raise
    finally:
        if sim is not None:
            sim.clear_all_callbacks()
            sim.clear_instance()
        app.close()


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = _parser().parse_args(raw_argv)
    try:
        from md_qd_swarm.citylite_adapter import resolve_artifact_path

        args.output = resolve_artifact_path(args.output)
        if not args._worker:
            return _run_supervised(raw_argv, args.output)
        payload = _audit(args)
        print(
            json.dumps(
                {
                    "status": "audited",
                    "domain_count": len(payload["domains"]),
                    "formal": False,
                }
            ),
            flush=True,
        )
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}), flush=True)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
