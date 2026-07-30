"""Generate evaluator-private target *candidates* from frozen C² PCD geometry.

This is deliberately not a target renderer or a C² adapter.  It identifies
clearance-qualified, non-boundary surface offsets in an upstream PCD occupancy
map.  A later evaluator-private target generator must still select a balanced
subset, inject the corresponding assets, and verify them against the runtime
collision and LOS implementations.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aerocity_method.contracts.io import finite_number, require_identifier
from aerocity_method.evaluation.target_search import Point3, SearchSensorContract

C2_PRIVATE_TARGET_CANDIDATE_SCHEMA_VERSION = "c2-private-target-candidate-v1"
GridCell = tuple[int, int, int]
_CARDINAL_DIRECTIONS: tuple[GridCell, ...] = (
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
)


def _point3(raw: Any, name: str) -> Point3:
    values = tuple(raw)
    if len(values) != 3:
        raise ValueError(f"{name} must contain exactly three coordinates")
    return tuple(finite_number(value, f"{name}[{index}]") for index, value in enumerate(values))  # type: ignore[return-value]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class C2MapBounds:
    world_min: Point3
    world_max: Point3

    def __post_init__(self) -> None:
        minimum = _point3(self.world_min, "world_min")
        maximum = _point3(self.world_max, "world_max")
        if any(minimum[index] >= maximum[index] for index in range(3)):
            raise ValueError("C2 world bounds must have positive extent")
        object.__setattr__(self, "world_min", minimum)
        object.__setattr__(self, "world_max", maximum)

    def contains_with_margin(self, point: Point3, margin_m: float) -> bool:
        return all(
            self.world_min[index] + margin_m <= point[index] <= self.world_max[index] - margin_m
            for index in range(3)
        )


@dataclass(frozen=True, slots=True)
class C2CandidateGenerationContract:
    resolution_m: float
    outward_clearance_m: float
    boundary_margin_m: float
    minimum_candidate_pool: int
    vertical_surfaces_only: bool = True
    observation_standoff_m: float | None = None
    corridor_sample_step_m: float | None = None
    schema_version: str = C2_PRIVATE_TARGET_CANDIDATE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != C2_PRIVATE_TARGET_CANDIDATE_SCHEMA_VERSION:
            raise ValueError("C2 candidate generation schema version mismatch")
        for name in ("resolution_m", "outward_clearance_m", "boundary_margin_m"):
            object.__setattr__(self, name, finite_number(getattr(self, name), name))
        if self.resolution_m <= 0.0:
            raise ValueError("resolution_m must be positive")
        if self.outward_clearance_m < self.resolution_m:
            raise ValueError("outward_clearance_m must cover at least one occupancy cell")
        clearance_steps = self.outward_clearance_m / self.resolution_m
        if not math.isclose(clearance_steps, round(clearance_steps), abs_tol=1e-9):
            raise ValueError("outward_clearance_m must be an integer number of cells")
        if self.boundary_margin_m < 0.0:
            raise ValueError("boundary_margin_m must be non-negative")
        if not isinstance(self.minimum_candidate_pool, int) or self.minimum_candidate_pool < 1:
            raise ValueError("minimum_candidate_pool must be a positive integer")
        if self.observation_standoff_m is None:
            if self.corridor_sample_step_m is not None:
                raise ValueError(
                    "corridor_sample_step_m requires observation_standoff_m"
                )
        else:
            standoff = finite_number(self.observation_standoff_m, "observation_standoff_m")
            if standoff <= 0.0:
                raise ValueError("observation_standoff_m must be positive")
            object.__setattr__(self, "observation_standoff_m", standoff)
            if self.corridor_sample_step_m is None:
                object.__setattr__(self, "corridor_sample_step_m", self.resolution_m * 0.5)
            else:
                sample_step = finite_number(
                    self.corridor_sample_step_m, "corridor_sample_step_m"
                )
                if sample_step <= 0.0:
                    raise ValueError("corridor_sample_step_m must be positive")
                object.__setattr__(self, "corridor_sample_step_m", sample_step)

    @property
    def clearance_steps(self) -> int:
        return int(round(self.outward_clearance_m / self.resolution_m))

    @property
    def visibility_corridor_enabled(self) -> bool:
        return self.observation_standoff_m is not None


@dataclass(frozen=True, slots=True)
class C2PrivateSurfaceCandidate:
    """Evaluator-private candidate; no public coordinate serializer exists."""

    surface_cell: GridCell = field(repr=False)
    surface_position: Point3 = field(repr=False)
    outward_normal: GridCell = field(repr=False)
    proposed_position: Point3 = field(repr=False)
    schema_version: str = C2_PRIVATE_TARGET_CANDIDATE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != C2_PRIVATE_TARGET_CANDIDATE_SCHEMA_VERSION:
            raise ValueError("C2 private surface candidate schema version mismatch")
        if len(self.surface_cell) != 3 or any(
            not isinstance(value, int) for value in self.surface_cell
        ):
            raise ValueError("surface_cell must be an integer triple")
        if self.outward_normal not in _CARDINAL_DIRECTIONS:
            raise ValueError("outward_normal must be cardinal")
        object.__setattr__(
            self,
            "surface_position",
            _point3(self.surface_position, "surface_position"),
        )
        object.__setattr__(
            self,
            "proposed_position",
            _point3(self.proposed_position, "proposed_position"),
        )


@dataclass(frozen=True, slots=True)
class C2PrivateCandidateAudit:
    scene_id: str
    pcd_sha256: str
    occupied_cells: int
    candidates: tuple[C2PrivateSurfaceCandidate, ...] = field(repr=False)
    contract: C2CandidateGenerationContract
    schema_version: str = C2_PRIVATE_TARGET_CANDIDATE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != C2_PRIVATE_TARGET_CANDIDATE_SCHEMA_VERSION:
            raise ValueError("C2 candidate audit schema version mismatch")
        require_identifier(self.scene_id, "scene_id")
        if len(self.pcd_sha256) != 64:
            raise ValueError("PCD hash must be a SHA-256 digest")
        if self.occupied_cells < 1:
            raise ValueError("candidate audit requires occupied cells")
        object.__setattr__(self, "candidates", tuple(self.candidates))

    def to_evaluator_aggregate(self) -> dict[str, object]:
        """Only aggregate counts are serializable before an evaluator is admitted."""

        normals = Counter(candidate.outward_normal for candidate in self.candidates)
        return {
            "schema_version": self.schema_version,
            "scene_id": self.scene_id,
            "pcd_sha256": self.pcd_sha256,
            "occupied_cells": self.occupied_cells,
            "candidate_pool_size": len(self.candidates),
            "minimum_candidate_pool": self.contract.minimum_candidate_pool,
            "candidate_pool_passed": len(self.candidates) >= self.contract.minimum_candidate_pool,
            "visibility_corridor_enabled": self.contract.visibility_corridor_enabled,
            "observation_standoff_m": self.contract.observation_standoff_m,
            "corridor_sample_step_m": self.contract.corridor_sample_step_m,
            "normal_counts": {
                ",".join(str(value) for value in normal): count
                for normal, count in sorted(normals.items())
            },
            "claim_limit": (
                "PCD occupancy candidate audit only. Candidate coordinates remain evaluator-"
                "private. A configured standoff corridor is an evaluator-side geometry "
                "prefilter, not a runtime collider, sensor, LOS, dwell, oracle, overlay or "
                "method result."
            ),
        }


@dataclass(frozen=True, slots=True)
class C2OccupancyGrid:
    cells: frozenset[GridCell]
    resolution_m: float
    pcd_sha256: str

    def __post_init__(self) -> None:
        resolution = finite_number(self.resolution_m, "resolution_m")
        if resolution <= 0.0:
            raise ValueError("resolution_m must be positive")
        if not self.cells:
            raise ValueError("C2 occupancy grid requires at least one cell")
        if any(len(cell) != 3 for cell in self.cells):
            raise ValueError("C2 occupancy cells must be triples")
        if len(self.pcd_sha256) != 64:
            raise ValueError("PCD hash must be a SHA-256 digest")
        object.__setattr__(self, "resolution_m", resolution)
        object.__setattr__(self, "cells", frozenset(self.cells))

    @classmethod
    def from_points(
        cls,
        points: list[Point3] | tuple[Point3, ...],
        *,
        resolution_m: float,
        pcd_sha256: str = "0" * 64,
    ) -> C2OccupancyGrid:
        resolution = finite_number(resolution_m, "resolution_m")
        cells = frozenset(
            tuple(int(round(coordinate / resolution)) for coordinate in _point3(point, "point"))
            for point in points
        )
        return cls(cells=cells, resolution_m=resolution, pcd_sha256=pcd_sha256)

    @classmethod
    def from_xyz_pcd(cls, path: Path, *, resolution_m: float) -> C2OccupancyGrid:
        """Read a frozen upstream XYZ PCD in binary or ASCII representation.

        C2 ships both encodings across its maps.  The parser deliberately accepts
        only three float XYZ fields and validates the declared point count, so a
        malformed or richer point cloud cannot silently become a candidate source.
        """

        path = path.resolve()
        header: dict[str, list[str]] = {}
        with path.open("rb") as stream:
            while True:
                line = stream.readline()
                if not line:
                    raise ValueError("PCD header ended before DATA declaration")
                decoded = line.decode("ascii").strip()
                if not decoded or decoded.startswith("#"):
                    continue
                fields = decoded.split()
                header[fields[0].upper()] = fields[1:]
                if fields[0].upper() == "DATA":
                    break
            if header.get("FIELDS") != ["x", "y", "z"]:
                raise ValueError("C2 PCD must expose exactly x y z fields")
            if header.get("SIZE") != ["4", "4", "4"] or header.get("TYPE") != ["F", "F", "F"]:
                raise ValueError("C2 PCD must use three float32 coordinates")
            if header.get("COUNT", ["1", "1", "1"]) != ["1", "1", "1"]:
                raise ValueError("C2 PCD coordinate count mismatch")
            data_format = header.get("DATA")
            if data_format not in (["binary"], ["ascii"]):
                raise ValueError("C2 PCD DATA must be binary or ascii")
            try:
                point_count = int(header["POINTS"][0])
            except (KeyError, IndexError, ValueError) as exc:
                raise ValueError("C2 PCD POINTS declaration is invalid") from exc
            payload = stream.read()
        if data_format == ["binary"]:
            if len(payload) != point_count * 12:
                raise ValueError("C2 PCD binary payload length mismatch")
            points = [tuple(values) for values in struct.iter_unpack("<fff", payload)]
        else:
            try:
                rows = payload.decode("ascii").splitlines()
            except UnicodeDecodeError as exc:
                raise ValueError("C2 ASCII PCD payload is not ASCII") from exc
            points = []
            for row_number, row in enumerate(rows, start=1):
                values = row.split()
                if not values:
                    continue
                if len(values) != 3:
                    raise ValueError(f"C2 ASCII PCD row {row_number} must contain exactly x y z")
                try:
                    points.append(tuple(float(value) for value in values))
                except ValueError as exc:
                    raise ValueError(f"C2 ASCII PCD row {row_number} has non-numeric data") from exc
            if len(points) != point_count:
                raise ValueError("C2 ASCII PCD point count mismatch")
        return cls.from_points(
            points,
            resolution_m=resolution_m,
            pcd_sha256=_sha256_file(path),
        )

    @classmethod
    def from_binary_xyz_pcd(cls, path: Path, *, resolution_m: float) -> C2OccupancyGrid:
        """Backward-compatible binary-only entry point used by legacy tests."""

        grid = cls.from_xyz_pcd(path, resolution_m=resolution_m)
        with path.open("rb") as stream:
            if b"DATA ascii" in stream.read():
                raise ValueError("C2 PCD must be binary")
        return grid

    def _position(self, cell: GridCell) -> Point3:
        return tuple(value * self.resolution_m for value in cell)  # type: ignore[return-value]

    def _clear_line_of_sight(
        self,
        sensor_position: Point3,
        target_position: Point3,
        *,
        sample_step_m: float,
    ) -> bool:
        """Conservative PCD ray check used only for private candidate prefiltering."""

        distance = math.sqrt(
            sum(
                (sensor_position[index] - target_position[index]) ** 2
                for index in range(3)
            )
        )
        if distance <= 1e-12:
            return False
        steps = max(1, math.ceil(distance / sample_step_m))
        for index in range(1, steps):
            fraction = index / steps
            point = tuple(
                sensor_position[axis]
                + fraction * (target_position[axis] - sensor_position[axis])
                for axis in range(3)
            )
            cell = tuple(round(value / self.resolution_m) for value in point)
            if cell in self.cells:
                return False
        return True

    def _has_legal_standoff_corridor(
        self,
        *,
        target_position: Point3,
        outward_normal: GridCell,
        bounds: C2MapBounds,
        contract: C2CandidateGenerationContract,
        sensor_contract: SearchSensorContract,
    ) -> bool:
        """Check one evaluator-only, normal-facing legal observation corridor."""

        assert contract.observation_standoff_m is not None
        assert contract.corridor_sample_step_m is not None
        if not (
            sensor_contract.min_range_m
            <= contract.observation_standoff_m
            <= sensor_contract.max_range_m
        ):
            raise ValueError(
                "observation_standoff_m must lie within the target sensor range"
            )
        sensor_position = tuple(
            target_position[index]
            + outward_normal[index] * contract.observation_standoff_m
            for index in range(3)
        )
        if not bounds.contains_with_margin(sensor_position, contract.boundary_margin_m):
            return False
        return self._clear_line_of_sight(
            sensor_position, target_position, sample_step_m=contract.corridor_sample_step_m
        )

    def generate_private_surface_candidates(
        self,
        *,
        scene_id: str,
        bounds: C2MapBounds,
        contract: C2CandidateGenerationContract,
        sensor_contract: SearchSensorContract | None = None,
    ) -> C2PrivateCandidateAudit:
        if not math.isclose(self.resolution_m, contract.resolution_m, abs_tol=1e-12):
            raise ValueError("PCD and candidate contract resolutions differ")
        if contract.visibility_corridor_enabled and sensor_contract is None:
            raise ValueError(
                "visibility-corridor candidate generation requires a sensor contract"
            )
        candidates: list[C2PrivateSurfaceCandidate] = []
        for cell in sorted(self.cells):
            surface_position = self._position(cell)
            for normal in _CARDINAL_DIRECTIONS:
                if contract.vertical_surfaces_only and normal[2] != 0:
                    continue
                if tuple(cell[index] + normal[index] for index in range(3)) in self.cells:
                    continue
                clearance_cells = tuple(
                    tuple(cell[index] + normal[index] * step for index in range(3))
                    for step in range(1, contract.clearance_steps + 1)
                )
                if any(clearance_cell in self.cells for clearance_cell in clearance_cells):
                    continue
                proposed = tuple(
                    surface_position[index] + normal[index] * contract.outward_clearance_m
                    for index in range(3)
                )
                if not bounds.contains_with_margin(proposed, contract.boundary_margin_m):
                    continue
                if contract.visibility_corridor_enabled and not self._has_legal_standoff_corridor(
                    target_position=proposed,  # type: ignore[arg-type]
                    outward_normal=normal,
                    bounds=bounds,
                    contract=contract,
                    sensor_contract=sensor_contract,  # type: ignore[arg-type]
                ):
                    continue
                candidates.append(
                    C2PrivateSurfaceCandidate(
                        surface_cell=cell,
                        surface_position=surface_position,
                        outward_normal=normal,
                        proposed_position=proposed,  # type: ignore[arg-type]
                    )
                )
        return C2PrivateCandidateAudit(
            scene_id=scene_id,
            pcd_sha256=self.pcd_sha256,
            occupied_cells=len(self.cells),
            candidates=tuple(candidates),
            contract=contract,
        )
