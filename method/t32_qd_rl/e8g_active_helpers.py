"""Minimal active helper surface required by the E8g live C3 executor.

These public-state, voxel-map and descriptor helpers replace archived script
imports.  The module has no Isaac import at import time.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch


COVERAGE_DESC = torch.tensor([0.88, 0.82, 0.95, 0.18, 0.42, 0.58, 0.80, 0.72], dtype=torch.float32)
SCHEMA_SCRAMBLE_PERM = torch.tensor([3, 6, 4, 7, 0, 2, 5, 1], dtype=torch.long)
RIVERMARK_HIDDEN_TARGET_MANIFEST_SCHEMA = "md_qd_swarm_t32_rivermark_layout_hidden_target_manifest_v1"
RIVERMARK_HIDDEN_TARGET_MANIFEST_KEYS = frozenset(
    {
        "audit_only",
        "base_seed",
        "geometry_owner",
        "layout_hash",
        "layout_id",
        "policy_loadable",
        "schema",
        "targets",
    }
)


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _point3_list(values: Any, *, name: str) -> list[list[float]]:
    if not isinstance(values, list):
        raise ValueError(f"{name} must be a list")
    points: list[list[float]] = []
    for index, value in enumerate(values):
        if not isinstance(value, (list, tuple)) or len(value) < 3:
            raise ValueError(f"{name}[{index}] is not xyz: {value!r}")
        points.append([float(value[0]), float(value[1]), float(value[2])])
    return points


def normalize_evaluator_hidden_targets(
    hidden_manifest: Mapping[str, Any],
    *,
    expected_target_ids: Sequence[str],
    expected_layout_id: str,
    expected_geometry_owner: str,
) -> list[tuple[float, float, float]]:
    """Strictly decode evaluator-only Rivermark target coordinates.

    The live runner consumes coordinates only for evaluator scoring. It must
    reject an old raw-xyz schema or a public/hidden manifest mix-up before
    Isaac starts; accepting either would corrupt target-index lineage.
    """
    if not isinstance(hidden_manifest, Mapping):
        raise ValueError("hidden evaluator manifest must be a JSON object")
    actual_keys = frozenset(str(key) for key in hidden_manifest)
    if actual_keys != RIVERMARK_HIDDEN_TARGET_MANIFEST_KEYS:
        missing = sorted(RIVERMARK_HIDDEN_TARGET_MANIFEST_KEYS - actual_keys)
        unexpected = sorted(actual_keys - RIVERMARK_HIDDEN_TARGET_MANIFEST_KEYS)
        raise ValueError(
            "hidden evaluator manifest schema keys differ "
            f"(missing={missing}, unexpected={unexpected})"
        )
    if hidden_manifest.get("schema") != RIVERMARK_HIDDEN_TARGET_MANIFEST_SCHEMA:
        raise ValueError("hidden evaluator manifest schema is not the active Rivermark v1 schema")
    if hidden_manifest.get("audit_only") is not True:
        raise ValueError("hidden evaluator manifest must be audit_only=true")
    if hidden_manifest.get("policy_loadable") is not False:
        raise ValueError("hidden evaluator manifest must be policy_loadable=false")
    if str(hidden_manifest.get("layout_id") or "") != str(expected_layout_id):
        raise ValueError("hidden evaluator manifest layout_id disagrees with public manifest")
    if str(hidden_manifest.get("geometry_owner") or "") != str(expected_geometry_owner):
        raise ValueError("hidden evaluator manifest geometry_owner disagrees with public manifest")

    expected_ids = tuple(str(value) for value in expected_target_ids)
    if not expected_ids or any(not value for value in expected_ids) or len(set(expected_ids)) != len(expected_ids):
        raise ValueError("public manifest must provide unique nonempty target_ids before hidden target normalization")
    raw_targets = hidden_manifest.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ValueError("hidden evaluator manifest targets must be a nonempty list")

    target_ids: list[str] = []
    points: list[tuple[float, float, float]] = []
    for index, raw_target in enumerate(raw_targets):
        if not isinstance(raw_target, Mapping) or frozenset(str(key) for key in raw_target) != {"target_id", "xyz_m"}:
            raise ValueError(f"hidden evaluator target[{index}] must contain exactly target_id and xyz_m")
        target_id = raw_target.get("target_id")
        if not isinstance(target_id, str) or not target_id:
            raise ValueError(f"hidden evaluator target[{index}].target_id must be a nonempty string")
        raw_xyz = raw_target.get("xyz_m")
        if not isinstance(raw_xyz, list) or len(raw_xyz) != 3:
            raise ValueError(f"hidden evaluator target[{index}].xyz_m must be a three-element list")
        xyz: list[float] = []
        for axis, value in enumerate(raw_xyz):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"hidden evaluator target[{index}].xyz_m[{axis}] must be finite numeric")
            xyz.append(float(value))
        target_ids.append(target_id)
        points.append((xyz[0], xyz[1], xyz[2]))
    if tuple(target_ids) != expected_ids:
        raise ValueError("hidden evaluator target_ids must exactly match public target_ids in order")
    return points


def _stage_prim_count() -> int:
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    return sum(1 for _ in stage.Traverse()) if stage is not None else 0


def _reference_city_scene(scene_usd: Path) -> dict[str, Any]:
    from pxr import UsdGeom
    from scripts import run_cf2x_multirotor_smoke as cf2x
    import omni.usd

    cf2x._new_stage()
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("failed to create clean USD stage")
    world = UsdGeom.Xform.Define(stage, "/World")
    static_scene = UsdGeom.Xform.Define(stage, "/World/StaticScene")
    added = bool(static_scene.GetPrim().GetReferences().AddReference(str(scene_usd), "/World"))
    return {
        "city_scene_reference_added": added,
        "city_scene_reference_prim": str(static_scene.GetPrim().GetPath()),
        "city_scene_reference_source_prim": "/World",
        "world_prim": str(world.GetPrim().GetPath()),
        "stage_prim_count_after_reference": _stage_prim_count(),
    }


def _finite_stats(values: torch.Tensor | None) -> dict[str, Any]:
    if values is None:
        return {"available": False}
    flat = values.detach().float().reshape(-1)
    finite = flat[torch.isfinite(flat)]
    if finite.numel() == 0:
        return {"available": True, "finite_count": 0, "total_count": int(flat.numel())}
    return {
        "available": True, "finite_count": int(finite.numel()), "total_count": int(flat.numel()),
        "min": float(finite.min().detach().cpu()), "mean": float(finite.mean().detach().cpu()),
        "max": float(finite.max().detach().cpu()),
    }


class VoxelMap:
    def __init__(self, bounds: list[float], *, resolution_xy_m: float, resolution_z_m: float) -> None:
        if len(bounds) < 6:
            raise ValueError("formal_scoring_volume_m must be [xmin,xmax,ymin,ymax,zmin,zmax]")
        self.xmin, self.xmax, self.ymin, self.ymax, self.zmin, self.zmax = [float(value) for value in bounds[:6]]
        self.res_xy, self.res_z = float(resolution_xy_m), float(resolution_z_m)
        self.nx = max(1, int(math.ceil((self.xmax - self.xmin) / self.res_xy)))
        self.ny = max(1, int(math.ceil((self.ymax - self.ymin) / self.res_xy)))
        self.nz = max(1, int(math.ceil((self.zmax - self.zmin) / self.res_z)))
        self.free: set[tuple[int, int, int]] = set()
        self.occupied: set[tuple[int, int, int]] = set()

    def _index(self, xyz: np.ndarray) -> tuple[int, int, int] | None:
        x, y, z = [float(value) for value in xyz[:3]]
        if x < self.xmin or x >= self.xmax or y < self.ymin or y >= self.ymax or z < self.zmin or z >= self.zmax:
            return None
        return (
            int((x - self.xmin) // self.res_xy), int((y - self.ymin) // self.res_xy),
            int((z - self.zmin) // self.res_z),
        )

    def mark_free(self, xyz: np.ndarray) -> None:
        index = self._index(xyz)
        if index is not None and index not in self.occupied:
            self.free.add(index)

    def mark_occupied(self, xyz: np.ndarray) -> None:
        index = self._index(xyz)
        if index is not None:
            self.occupied.add(index)
            self.free.discard(index)

    def counts(self) -> dict[str, Any]:
        capacity = self.nx * self.ny * self.nz
        free_count, occupied_count = len(self.free), len(self.occupied)
        return {
            "grid_shape": [self.nx, self.ny, self.nz], "capacity": int(capacity),
            "free_count": free_count, "occupied_count": occupied_count,
            "unknown_count": max(0, capacity - free_count - occupied_count),
            "observed_count": free_count + occupied_count,
        }


def _integrate_lidar_to_map(
    voxel_map: VoxelMap, sensor_suite: Any, *, max_rays_per_agent: int, free_samples_per_ray: int,
) -> dict[str, Any]:
    lidar = sensor_suite.lidar
    if lidar is None:
        return {"integrated": False, "reason": "lidar_not_mounted"}
    try:
        pos, hits = lidar.data.pos_w.detach().float(), lidar.data.ray_hits_w.detach().float()
        if pos.ndim != 2 or hits.ndim != 3:
            return {"integrated": False, "reason": f"unexpected_shapes pos={tuple(pos.shape)} hits={tuple(hits.shape)}"}
        distances = torch.linalg.norm(hits - pos.unsqueeze(1), dim=-1)
        finite = torch.isfinite(distances) & torch.isfinite(hits).all(dim=-1)
        finite &= (distances > 0.05) & (distances < 0.995 * float(lidar.cfg.max_distance))
        integrated = free_marks = occupied_marks = 0
        for agent_index in range(int(hits.shape[0])):
            ray_indices = torch.nonzero(finite[agent_index], as_tuple=False).flatten()[:max_rays_per_agent]
            origin = pos[agent_index].detach().cpu().numpy()
            for ray_index in ray_indices.detach().cpu().tolist():
                hit = hits[agent_index, int(ray_index)].detach().cpu().numpy()
                for sample_index in range(1, int(free_samples_per_ray) + 1):
                    voxel_map.mark_free(origin + sample_index / float(free_samples_per_ray + 1) * (hit - origin))
                    free_marks += 1
                voxel_map.mark_occupied(hit)
                occupied_marks += 1
                integrated += 1
        return {
            "integrated": True, "finite_hit_count": int(torch.count_nonzero(finite).detach().cpu()),
            "integrated_ray_count": integrated, "free_marks_attempted": free_marks,
            "occupied_marks_attempted": occupied_marks, "max_rays_per_agent": int(max_rays_per_agent),
        }
    except Exception as exc:
        return {"integrated": False, "reason": repr(exc), "traceback": traceback.format_exc()}


def _feasible_descriptor_tokens(count: int, *, rng_seed: int = 20260630) -> list[torch.Tensor]:
    rng = random.Random(rng_seed)
    anchors = [(1.00, .92, .98, .04, .85), (.86, .28, .82, .16, .18), (.78, .58, .72, .25, .48), (.92, .38, .88, .16, .10), (.74, .86, .70, .30, .74), (.82, .48, .78, .22, .34)]
    tokens: list[torch.Tensor] = []
    while len(tokens) < count:
        spread, role_entropy, slot_entropy, revisit, scout_ratio = anchors[len(tokens) % len(anchors)]
        spread = max(0.0, min(1.0, spread + rng.uniform(-.045, .045)))
        role_entropy = max(0.0, min(1.0, role_entropy + rng.uniform(-.075, .075)))
        slot_entropy = max(0.0, min(1.0, slot_entropy + rng.uniform(-.065, .065)))
        revisit = max(0.0, min(1.0, revisit + rng.uniform(-.075, .075)))
        scout_ratio = max(0.0, min(1.0, scout_ratio + rng.uniform(-.075, .075)))
        tokens.append(torch.tensor([spread, role_entropy, slot_entropy, revisit, .45, min(1.0, role_entropy * .8 + .1), scout_ratio, slot_entropy], dtype=torch.float32))
    return tokens[:count]


def _slot_from_xyz(xyz: list[float] | tuple[float, float, float], volume: list[float]) -> int:
    xmin, xmax, ymin, ymax = [float(value) for value in volume[:4]]
    x_bin = max(0, min(3, int((float(xyz[0]) - xmin) / max(1e-6, xmax - xmin) * 4.0)))
    y_bin = max(0, min(2, int((float(xyz[1]) - ymin) / max(1e-6, ymax - ymin) * 3.0)))
    return y_bin * 4 + x_bin


def _slot_center(slot: int, volume: list[float], z: float) -> tuple[float, float, float]:
    xmin, xmax, ymin, ymax = [float(value) for value in volume[:4]]
    return (
        xmin + (int(slot) % 4 + .5) * (xmax - xmin) / 4.0,
        ymin + (int(slot) // 4 + .5) * (ymax - ymin) / 3.0,
        float(z),
    )


def _make_obs(
    xyz: list[float] | tuple[float, float, float], *, slot: int, agent_id: int,
    step_fraction: float, volume: list[float], cfg: Any,
) -> torch.Tensor:
    xmin, xmax, ymin, ymax, zmin, zmax = [float(value) for value in volume[:6]]
    x, y, z = [float(value) for value in xyz[:3]]
    obs = torch.zeros(cfg.obs_dim, dtype=torch.float32)
    obs[0:3] = torch.tensor([(x - xmin) / max(1e-6, xmax - xmin), (y - ymin) / max(1e-6, ymax - ymin), (z - zmin) / max(1e-6, zmax - zmin)])
    obs[3 + slot] = 1.0
    for offset in (-1, 1):
        neighbor = slot + offset
        if 0 <= neighbor < 12:
            obs[3 + neighbor] = max(float(obs[3 + neighbor]), .35)
    obs[15:27] = 1.0
    obs[27 + (0 if z < 8 else 1 if z < 11 else 2 if z < 14 else 3)] = 1.0
    obs[31:36] = torch.tensor([float(agent_id) / 7.0, float(step_fraction), math.sin(2 * math.pi * step_fraction), math.cos(2 * math.pi * step_fraction), 1.0])
    for index in range(36, cfg.obs_dim):
        obs[index] = math.sin(.13 * index + x * .01 + y * .015 + z * .02)
    return obs
