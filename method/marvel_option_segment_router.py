"""Tiny target-to-schedule router for MARVEL option-segment warmstart."""

from __future__ import annotations

from typing import Mapping, Sequence

import torch
from torch import nn

from method.marvel_option_segment_interface import FROZEN_DESCRIPTOR_AXES, schedule_names


ROUTER_SCHEDULE_CLASSES: tuple[str, ...] = ("official",) + schedule_names()


class OptionSegmentRouterNet(nn.Module):
    """Small MLP that maps frozen descriptor target deltas to schedule logits."""

    def __init__(self, hidden_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(len(FROZEN_DESCRIPTOR_AXES), int(hidden_dim)),
            nn.Tanh(),
            nn.Linear(int(hidden_dim), len(ROUTER_SCHEDULE_CLASSES)),
        )

    def forward(self, target_delta: torch.Tensor) -> torch.Tensor:
        return self.net(target_delta.float())


STATE_ROUTER_SCHEDULE_CLASSES: tuple[str, ...] = ROUTER_SCHEDULE_CLASSES


class StateConditionedOptionSegmentRouterNet(nn.Module):
    """Router that also sees neutral/current descriptor state."""

    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        input_dim = len(FROZEN_DESCRIPTOR_AXES) * 2 + 1
        self.net = nn.Sequential(
            nn.Linear(input_dim, int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), len(STATE_ROUTER_SCHEDULE_CLASSES)),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features.float())


def target_delta_vector(target_delta: Mapping[str, float]) -> list[float]:
    return [float(target_delta.get(axis, 0.0)) for axis in FROZEN_DESCRIPTOR_AXES]


def schedule_to_index(schedule_name: str) -> int:
    try:
        return ROUTER_SCHEDULE_CLASSES.index(str(schedule_name))
    except ValueError as exc:
        raise ValueError(f"unknown option schedule class: {schedule_name}") from exc


def index_to_schedule(index: int) -> str:
    return ROUTER_SCHEDULE_CLASSES[int(index)]


def predict_schedule(model: nn.Module, target_delta: Mapping[str, float], *, device: str | torch.device = "cpu") -> str:
    model.eval()
    tensor = torch.tensor([target_delta_vector(target_delta)], dtype=torch.float32, device=torch.device(device))
    with torch.no_grad():
        index = int(model(tensor).argmax(dim=-1).item())
    return index_to_schedule(index)


def batch_from_rows(rows: Sequence[Mapping[str, object]]) -> tuple[torch.Tensor, torch.Tensor]:
    xs = []
    ys = []
    for row in rows:
        target_delta = row.get("target_delta")
        if not isinstance(target_delta, Mapping):
            continue
        schedule = str(row.get("schedule_name", ""))
        if schedule not in ROUTER_SCHEDULE_CLASSES:
            continue
        xs.append(target_delta_vector(target_delta))
        ys.append(schedule_to_index(schedule))
    if not xs:
        raise ValueError("no router-compatible rows")
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)


def state_router_feature_vector(row: Mapping[str, object]) -> list[float]:
    target_delta = row.get("target_delta")
    neutral_axes = row.get("neutral_axes")
    if not isinstance(target_delta, Mapping):
        target_delta = {}
    if not isinstance(neutral_axes, Mapping):
        neutral_axes = {}
    out = [float(target_delta.get(axis, 0.0)) for axis in FROZEN_DESCRIPTOR_AXES]
    out.extend(float(neutral_axes.get(axis, 0.0)) for axis in FROZEN_DESCRIPTOR_AXES)
    out.append(float(row.get("neutral_explored_rate", 0.0)))
    return out


def state_schedule_to_index(schedule_name: str) -> int:
    try:
        return STATE_ROUTER_SCHEDULE_CLASSES.index(str(schedule_name))
    except ValueError as exc:
        raise ValueError(f"unknown state router schedule class: {schedule_name}") from exc


def state_index_to_schedule(index: int) -> str:
    return STATE_ROUTER_SCHEDULE_CLASSES[int(index)]


def state_batch_from_rows(rows: Sequence[Mapping[str, object]]) -> tuple[torch.Tensor, torch.Tensor]:
    xs = []
    ys = []
    for row in rows:
        if not bool(row.get("accepted", True)):
            continue
        schedule = str(row.get("schedule_name", ""))
        if schedule not in STATE_ROUTER_SCHEDULE_CLASSES:
            continue
        xs.append(state_router_feature_vector(row))
        ys.append(state_schedule_to_index(schedule))
    if not xs:
        raise ValueError("no state-router-compatible rows")
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long)
