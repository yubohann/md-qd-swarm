"""Frozen pure-Python M0 performance smoke with explicit environment evidence."""

from __future__ import annotations

import platform
import statistics
import sys
import time
import tracemalloc
from typing import Any

from aerocity_method.archives.qd import ArchiveSpec, DescriptorAxis, Elite, QDArchive
from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.contracts.models import ABI_VERSION, FragmentReplayRecord
from aerocity_method.graphs.builder import build_candidate_graph
from aerocity_method.learning.rb_sf_sac import RBSFSAC, RBSFSACConfig
from aerocity_method.learning.replay import CandidateTransition, FragmentReplayBuffer
from aerocity_method.runtime.process_boundary import build_public_request, validate_public_request
from aerocity_method.toy import _context, _manifest

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - dependency report is tested elsewhere
    torch = None


def _elapsed(operation: Any) -> float:
    started = time.perf_counter()
    operation()
    return time.perf_counter() - started


def _transition(index: int) -> CandidateTransition:
    return CandidateTransition(
        context=(0.0, 1.0),
        candidates=((0.0, 0.0), (1.0, 1.0)),
        legal_mask=(True, True),
        action=index % 2,
        reward=1.0,
        cost=0.1,
        preference=(),
        behavior_features=(),
        next_context=(0.1, 0.9),
        next_candidates=((0.2, 0.1), (0.8, 0.9)),
        next_legal_mask=(True, True),
        next_preference=(),
        done=False,
        duration=2.0,
        receipt_hash=canonical_sha256({"performance-transition": index}),
    )


def run_performance_smoke(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("schema_version") != ABI_VERSION:
        raise ValueError("performance config schema mismatch")
    workload = config["workload"]
    limits = config["limits"]
    context = _context()
    graph_manifests = tuple(
        _manifest(
            context,
            f"performance-candidate-{index}",
            f"uav-{index % 8}",
            float(index),
            ((index % 16) / 15.0, ((index // 16) % 8) / 7.0),
            float(index % 11) / 10.0,
        )
        for index in range(workload["graph_candidates"])
    )
    timings: dict[str, float] = {}
    timings["graph_seconds"] = _elapsed(lambda: build_candidate_graph(graph_manifests))

    archive = QDArchive(
        ArchiveSpec(
            (DescriptorAxis("x", 0.0, 1.0, 16), DescriptorAxis("z", 0.0, 1.0, 16))
        )
    )

    def populate_archive() -> None:
        for index in range(workload["archive_operations"]):
            x = (index % 16) / 15.0
            z = ((index // 16) % 16) / 15.0
            archive.add_or_update(
                Elite(
                    candidate_id=f"elite-{index}",
                    manifest_hash=canonical_sha256({"manifest": index}),
                    behavior_hash=canonical_sha256({"behavior": index}),
                    realised_descriptor=(x, z),
                    quality=float(index),
                    cost=0.1,
                    feasible=True,
                    source="performance-smoke",
                )
            )

    timings["archive_seconds"] = _elapsed(populate_archive)

    replay = FragmentReplayBuffer(4096, seed=17)

    def populate_replay() -> None:
        for index in range(workload["replay_operations"]):
            replay.add(
                FragmentReplayRecord(
                    instance_fragment_id=f"fragment-{index}",
                    fragment_type_hash=canonical_sha256({"type": index % 4}),
                    receipt_hash=canonical_sha256({"receipt": index}),
                    context_hash=context.digest,
                    labels=(("coverage", float(index % 7)),),
                )
            )

    tracemalloc.start()
    timings["replay_seconds"] = _elapsed(populate_replay)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    measurements: dict[str, float] = {
        **timings,
        "replay_peak_mb": peak_bytes / (1024.0 * 1024.0),
    }

    request_manifests = graph_manifests[:8]

    def boundary_round_trips() -> None:
        for _ in range(workload["boundary_round_trips"]):
            request = build_public_request(
                context,
                request_manifests,
                tuple(True for _ in request_manifests),
            )
            validate_public_request(request)

    measurements["boundary_seconds"] = _elapsed(boundary_round_trips)
    dependency_ready = torch is not None
    if dependency_ready:
        method = RBSFSAC(
            RBSFSACConfig(context_dim=2, candidate_dim=2, hidden_dim=16), seed=19
        )
        batch = tuple(_transition(index) for index in range(workload["rl_batch_size"]))
        method.update(batch)
        measurements["rl_seconds"] = _elapsed(
            lambda: [method.update(batch) for _ in range(workload["rl_updates"])]
        )
    else:
        measurements["rl_seconds"] = float("inf")
    checks = {
        name: measurements[name] <= float(limit)
        for name, limit in limits.items()
    }
    return {
        "schema_version": ABI_VERSION,
        "profile_id": config["profile_id"],
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": None if torch is None else torch.__version__,
        },
        "workload": workload,
        "limits": limits,
        "measurements": measurements,
        "checks": checks,
        "dependency_ready": dependency_ready,
        "status": "PASS" if dependency_ready and all(checks.values()) else "FAIL",
    }


def run_performance_smoke_trials(config: dict[str, Any], *, trials: int = 3) -> dict[str, Any]:
    """Use a small odd-numbered sample to reject host-scheduling noise.

    This is a regression smoke, not an HM3D timing result.  A single absolute
    timing sample is too sensitive to process scheduling on a shared Windows
    workstation, so the pass/fail value is the per-metric median of three
    independent samples.  Individual samples are retained for diagnosis.
    """

    if not isinstance(trials, int) or isinstance(trials, bool) or trials < 3 or trials % 2 == 0:
        raise ValueError("performance smoke trials must be an odd integer >= 3")
    reports = tuple(run_performance_smoke(config) for _ in range(trials))
    names = tuple(reports[0]["measurements"])
    median_measurements = {
        name: statistics.median(float(report["measurements"][name]) for report in reports)
        for name in names
    }
    limits = reports[0]["limits"]
    checks = {name: median_measurements[name] <= float(limits[name]) for name in names}
    dependency_ready = all(bool(report["dependency_ready"]) for report in reports)
    return {
        "schema_version": ABI_VERSION,
        "profile_id": config["profile_id"],
        "trial_count": trials,
        "environment": reports[0]["environment"],
        "workload": reports[0]["workload"],
        "limits": limits,
        "measurements": median_measurements,
        "trial_measurements": [report["measurements"] for report in reports],
        "checks": checks,
        "dependency_ready": dependency_ready,
        "status": "PASS" if dependency_ready and all(checks.values()) else "FAIL",
    }
