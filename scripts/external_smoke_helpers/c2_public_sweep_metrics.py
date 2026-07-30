"""Python 3.8-compatible public-geometry sweep planner for C2.

The planner consumes only C2's frozen public map PCD, start state and numeric
route configuration.  It has no target-, evaluator-, or learned-policy input.
"""

# ruff: noqa: I001, UP015

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections import deque


SCHEMA_VERSION = "c2-public-geometry-sweep-v1"


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


def _positive(value, label):
    value = _finite(value, label)
    if value <= 0.0:
        raise ValueError(f"{label} must be positive")
    return value


def _point3(value, label):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must be an xyz triple")
    return tuple(_finite(item, f"{label}[{index}]") for index, item in enumerate(value))


def _grid_coordinate(value, resolution):
    return int(math.floor(value / resolution + 0.5))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _read_xyz_pcd(path):
    header = {}
    with open(path, "rb") as stream:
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
            raise ValueError("public sweep PCD must contain exactly x y z fields")
        if header.get("SIZE") != ["4", "4", "4"] or header.get("TYPE") != ["F", "F", "F"]:
            raise ValueError("public sweep PCD must use float32 xyz")
        if header.get("COUNT", ["1", "1", "1"]) != ["1", "1", "1"]:
            raise ValueError("public sweep PCD coordinate count mismatch")
        try:
            point_count = int(header["POINTS"][0])
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError("public sweep PCD point count is invalid") from exc
        payload = stream.read()
    data = header.get("DATA")
    if data == ["binary"]:
        if len(payload) != point_count * 12:
            raise ValueError("public sweep PCD binary payload length mismatch")
        return list(struct.iter_unpack("<fff", payload))
    if data == ["ascii"]:
        rows = payload.decode("ascii").splitlines()
        points = []
        for row in rows:
            values = row.split()
            if not values:
                continue
            if len(values) != 3:
                raise ValueError("public sweep PCD ascii row is invalid")
            points.append(tuple(float(value) for value in values))
        if len(points) != point_count:
            raise ValueError("public sweep PCD ascii point count mismatch")
        return points
    raise ValueError("public sweep PCD DATA must be binary or ascii")


class PublicSweepConfig:
    def __init__(self, payload):
        expected = {
            "schema_version",
            "benchmark_id",
            "scene_id",
            "pcd_sha256",
            "world_min",
            "world_max",
            "initial_positions",
            "flight_z_m",
            "grid_resolution_m",
            "horizontal_clearance_m",
            "vertical_clearance_m",
            "candidate_spacing_m",
            "max_route_length_m",
            "segment_duration_seconds",
            "command_rate_hz",
            "claim_limit",
        }
        if set(payload) != expected:
            raise ValueError("public sweep config fields mismatch")
        if payload["schema_version"] != SCHEMA_VERSION:
            raise ValueError("public sweep config schema mismatch")
        if payload["benchmark_id"] != "C2-Explorer-MARSIM":
            raise ValueError("public sweep benchmark mismatch")
        if payload["scene_id"] != "cubicle_office":
            raise ValueError("public sweep scene is not frozen for this calibration")
        pcd_hash = str(payload["pcd_sha256"])
        if len(pcd_hash) != 64:
            raise ValueError("public sweep PCD hash is invalid")
        self.scene_id = payload["scene_id"]
        self.pcd_sha256 = pcd_hash
        self.world_min = _point3(payload["world_min"], "world_min")
        self.world_max = _point3(payload["world_max"], "world_max")
        if any(self.world_min[index] >= self.world_max[index] for index in range(3)):
            raise ValueError("public sweep bounds are invalid")
        starts = payload["initial_positions"]
        if not isinstance(starts, list) or len(starts) != 2:
            raise ValueError("public sweep needs two frozen initial positions")
        self.initial_positions = tuple(
            _point3(value, f"initial_positions[{index}]")
            for index, value in enumerate(starts)
        )
        self.flight_z_m = _positive(payload["flight_z_m"], "flight_z_m")
        self.grid_resolution_m = _positive(payload["grid_resolution_m"], "grid_resolution_m")
        self.horizontal_clearance_m = _positive(
            payload["horizontal_clearance_m"], "horizontal_clearance_m"
        )
        self.vertical_clearance_m = _positive(
            payload["vertical_clearance_m"], "vertical_clearance_m"
        )
        self.candidate_spacing_m = _positive(
            payload["candidate_spacing_m"], "candidate_spacing_m"
        )
        self.max_route_length_m = _positive(
            payload["max_route_length_m"], "max_route_length_m"
        )
        self.segment_duration_seconds = _positive(
            payload["segment_duration_seconds"], "segment_duration_seconds"
        )
        self.command_rate_hz = _positive(payload["command_rate_hz"], "command_rate_hz")
        if not isinstance(payload["claim_limit"], str) or not payload["claim_limit"].strip():
            raise ValueError("public sweep claim_limit is missing")

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as stream:
            return cls(json.load(stream))


class C2PublicGeometrySweep:
    def __init__(self, config, pcd_path):
        self.config = config
        self.pcd_path = pcd_path
        observed_hash = _sha256(pcd_path)
        if observed_hash != config.pcd_sha256:
            raise ValueError("public sweep PCD hash mismatch")
        points = _read_xyz_pcd(pcd_path)
        self.pcd_point_count = len(points)
        self.resolution = config.grid_resolution_m
        self.x_min = int(math.ceil(config.world_min[0] / self.resolution))
        self.x_max = int(math.floor(config.world_max[0] / self.resolution))
        self.y_min = int(math.ceil(config.world_min[1] / self.resolution))
        self.y_max = int(math.floor(config.world_max[1] / self.resolution))
        occupied = set()
        lower_z = config.flight_z_m - config.vertical_clearance_m
        upper_z = config.flight_z_m + config.vertical_clearance_m
        for x, y, z in points:
            if lower_z <= z <= upper_z:
                occupied.add(
                    (_grid_coordinate(x, self.resolution), _grid_coordinate(y, self.resolution))
                )
        radius = int(math.ceil(config.horizontal_clearance_m / self.resolution))
        blocked = set()
        for cell_x, cell_y in occupied:
            for delta_x in range(-radius, radius + 1):
                for delta_y in range(-radius, radius + 1):
                    squared_distance = (delta_x * delta_x + delta_y * delta_y) * (
                        self.resolution * self.resolution
                    )
                    if squared_distance <= config.horizontal_clearance_m**2 + 1e-12:
                        blocked.add((cell_x + delta_x, cell_y + delta_y))
        self.blocked = blocked

    def _inside(self, cell):
        return self.x_min <= cell[0] <= self.x_max and self.y_min <= cell[1] <= self.y_max

    def _free(self, cell):
        return self._inside(cell) and cell not in self.blocked

    def _neighbors(self, cell):
        for delta_x, delta_y in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            candidate = (cell[0] + delta_x, cell[1] + delta_y)
            if self._free(candidate):
                yield candidate

    def _nearest_free(self, start):
        initial = (
            _grid_coordinate(start[0], self.resolution),
            _grid_coordinate(start[1], self.resolution),
        )
        if self._free(initial):
            return initial
        for radius in range(1, 12):
            candidates = []
            for delta_x in range(-radius, radius + 1):
                for delta_y in range(-radius, radius + 1):
                    if max(abs(delta_x), abs(delta_y)) != radius:
                        continue
                    cell = (initial[0] + delta_x, initial[1] + delta_y)
                    if self._free(cell):
                        candidates.append(cell)
            if candidates:
                return min(
                    candidates,
                    key=lambda cell: (cell[0] - initial[0]) ** 2
                    + (cell[1] - initial[1]) ** 2,
                )
        raise ValueError("public sweep cannot find a free start cell")

    def _bfs(self, start):
        parents = {start: None}
        distances = {start: 0}
        queue = deque([start])
        while queue:
            cell = queue.popleft()
            for candidate in self._neighbors(cell):
                if candidate in parents:
                    continue
                parents[candidate] = cell
                distances[candidate] = distances[cell] + 1
                queue.append(candidate)
        return parents, distances

    @staticmethod
    def _recover_path(parents, destination):
        path = []
        current = destination
        while current is not None:
            path.append(current)
            current = parents[current]
        path.reverse()
        return path

    def _candidate_cells(self, reachable, agent_index):
        stride = max(1, int(round(self.config.candidate_spacing_m / self.resolution)))
        candidates = []
        for cell in reachable:
            if (cell[0] + agent_index) % stride == 0 and (cell[1] - agent_index) % stride == 0:
                candidates.append(cell)
        if not candidates:
            candidates = list(reachable)
        return sorted(candidates)

    def _route_cells(self, start, agent_index):
        current = self._nearest_free(start)
        route = [current]
        selected = [current]
        accumulated_steps = 0
        visited_destinations = set([current])
        for _ in range(24):
            parents, distances = self._bfs(current)
            remaining_steps = int(math.floor(
                (self.config.max_route_length_m / self.resolution) - accumulated_steps
            ))
            if remaining_steps < 1:
                break
            candidates = self._candidate_cells(distances.keys(), agent_index)
            ranked = []
            for candidate in candidates:
                if candidate in visited_destinations:
                    continue
                distance = distances.get(candidate)
                if distance is None or distance < 2 or distance > remaining_steps:
                    continue
                spread = min(
                    math.hypot(candidate[0] - previous[0], candidate[1] - previous[1])
                    for previous in selected
                )
                score = 2.0 * spread - 0.20 * distance
                ranked.append((score, -distance, candidate))
            if not ranked:
                break
            _, _, destination = max(ranked)
            path = self._recover_path(parents, destination)
            route.extend(path[1:])
            accumulated_steps += len(path) - 1
            selected.append(destination)
            visited_destinations.add(destination)
            current = destination
        if len(route) < 2:
            raise ValueError("public sweep route has no safe traversal")
        return route

    def plan(self):
        routes = []
        for agent_index, start in enumerate(self.config.initial_positions):
            cells = self._route_cells(start, agent_index + 1)
            route = [
                (cell[0] * self.resolution, cell[1] * self.resolution, self.config.flight_z_m)
                for cell in cells
            ]
            routes.append(route)
        return tuple(routes)

    def public_summary(self, routes):
        return {
            "schema_version": SCHEMA_VERSION,
            "scene_id": self.config.scene_id,
            "pcd_sha256": self.config.pcd_sha256,
            "pcd_point_count": self.pcd_point_count,
            "agent_count": len(routes),
            "grid_resolution_m": self.config.grid_resolution_m,
            "horizontal_clearance_m": self.config.horizontal_clearance_m,
            "vertical_clearance_m": self.config.vertical_clearance_m,
            "flight_z_m": self.config.flight_z_m,
            "route_waypoint_counts": [len(route) for route in routes],
            "route_lengths_m": [
                sum(
                    math.dist(route[index - 1], route[index])
                    for index in range(1, len(route))
                )
                for route in routes
            ],
            "target_visibility": "public_geometry_only",
            "claim_limit": (
                "Static public-geometry sweep only. It does not receive target truth, target "
                "coordinates, target IDs, detector output, an oracle outcome, or learned scores."
            ),
        }
