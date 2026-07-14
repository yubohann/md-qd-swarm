"""POGEMA adapter placeholder with proxy fallback.

POGEMA is discrete/grid-based. Until the dependency is installed, this adapter
keeps the same evaluator interface and uses the deterministic public proxy.
"""

from __future__ import annotations

from typing import Any

from envs.mission_spec import MissionSpec
from envs.public_adapters.proxy_swarm import evaluate_proxy


def evaluate(mission: MissionSpec, candidate_id: str, values: dict[str, Any], *, fidelity: str) -> dict[str, float]:
    return evaluate_proxy(mission, candidate_id, values, fidelity=fidelity)
