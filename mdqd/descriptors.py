"""Mission, topology, and behavior descriptors."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Descriptor:
    names: tuple[str, ...]
    values: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        return {"names": list(self.names), "values": list(self.values)}


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def extract_descriptor(metrics: dict[str, float]) -> Descriptor:
    """First-paper descriptor: compact, interpretable, and easy to plot."""

    names = (
        "formation_compactness",
        "search_dispersion",
        "communication_load",
        "path_aggressiveness",
    )
    values = (
        _clip(metrics.get("formation_compactness", 0.5)),
        _clip(metrics.get("search_dispersion", 0.5)),
        _clip(metrics.get("communication_load", 0.5)),
        _clip(metrics.get("path_aggressiveness", 0.5)),
    )
    return Descriptor(names=names, values=values)


def project_descriptor(descriptor: Descriptor, metrics: dict[str, float], mode: str) -> Descriptor:
    """Project the measured descriptor into an archive descriptor space."""

    values = dict(zip(descriptor.names, descriptor.values))
    communication = _clip(values.get("communication_load", metrics.get("communication_load", 0.5)))
    coverage = _clip(metrics.get("coverage_rate", metrics.get("vmas_targets_covered", 0.0) / max(1.0, metrics.get("vmas_n_targets", 1.0))))
    targets = _clip(metrics.get("vmas_targets_covered", 0.0) / max(1.0, metrics.get("vmas_n_targets", 1.0)))
    compactness = _clip(values.get("formation_compactness", metrics.get("formation_compactness", 0.5)))
    dispersion = _clip(values.get("search_dispersion", metrics.get("search_dispersion", 0.5)))
    aggressiveness = _clip(values.get("path_aggressiveness", metrics.get("path_aggressiveness", 0.5)))
    if mode == "original4d":
        return descriptor
    if mode == "comm_coverage":
        return Descriptor(names=("communication_load", "coverage_rate"), values=(communication, coverage))
    if mode == "comm_targets":
        return Descriptor(names=("communication_load", "targets_covered_norm"), values=(communication, targets))
    if mode == "compact_comm":
        return Descriptor(names=("formation_compactness", "communication_load"), values=(compactness, communication))
    if mode == "dispersion_comm":
        return Descriptor(names=("search_dispersion", "communication_load"), values=(dispersion, communication))
    if mode == "comm_aggressiveness":
        return Descriptor(names=("communication_load", "path_aggressiveness"), values=(communication, aggressiveness))
    if mode == "comm_action_variance":
        action_variance = _clip(metrics.get("role_action_variance_norm", metrics.get("per_step_action_variance_mean_norm", 0.0)))
        return Descriptor(names=("communication_load", "role_action_variance_norm"), values=(communication, action_variance))
    raise ValueError(f"unknown descriptor projection mode: {mode}")


def descriptor_distance(a: Descriptor, b: Descriptor) -> float:
    return sum((x - y) ** 2 for x, y in zip(a.values, b.values)) ** 0.5
