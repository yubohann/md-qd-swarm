"""Run target-free QD richness pilots on a CPU fixture or frozen native scan."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from md_qd_swarm.cli import _nested_default_starts
from md_qd_swarm.contracts import EpisodeSpec, ScenarioSpec
from md_qd_swarm.experiment_runtime import write_json_atomic
from md_qd_swarm.native_evidence import (
    NativeEvidenceError,
    NativeGeometryScan,
    generate_native_targets,
    load_json,
)
from md_qd_swarm.runtime.baselines import executable_baseline_ids, generate_baseline_candidates
from md_qd_swarm.runtime.candidates import CandidateGenerationBudget, generate_route_candidates
from md_qd_swarm.runtime.richness import audit_candidate_richness, audit_native_target_richness
from md_qd_swarm.scene.catalogue import default_citylite_catalogue
from md_qd_swarm.scene.native_catalogue import catalogue_from_native_scan
from md_qd_swarm.taskgen.diagnostics import distribution_diagnostics
from md_qd_swarm.taskgen.generator import generate_targets


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario-seed", type=int, default=2026072601)
    parser.add_argument("--candidate-seed", type=int, default=2026072602)
    parser.add_argument("--native-geometry", type=Path)
    args = parser.parse_args()

    native_scan = (
        NativeGeometryScan.from_payload(load_json(args.native_geometry))
        if args.native_geometry is not None
        else None
    )
    catalogue = (
        catalogue_from_native_scan(native_scan)
        if native_scan is not None
        else default_citylite_catalogue()
    )
    scenario = ScenarioSpec(
        catalogue.scene_id,
        catalogue.layout_hash,
        catalogue.overlay_hash,
        catalogue.content_hash,
        args.scenario_seed,
        32,
        "mixed",
        "medium",
        "balanced-3d",
        4,
        4.0,
        0.5,
    )
    manifest = generate_targets(scenario, catalogue) if native_scan is None else None
    fleet_rows: dict[str, object] = {}
    episodes: dict[int, EpisodeSpec] = {}
    for fleet_size in (1, 2, 4, 8):
        episode = EpisodeSpec.from_scenario(
            scenario,
            fleet_size=fleet_size,
            agent_start_pose_ids=_nested_default_starts(catalogue, fleet_size),
            recognition_range_m=10.0,
            camera_pitch_deg=15.0,
            time_budget_s=300.0,
            communication="delayed",
        )
        episodes[fleet_size] = episode
        candidates = generate_route_candidates(
            episode=episode.public_spec,
            catalogue=catalogue,
            seed=args.candidate_seed + fleet_size,
            budget=CandidateGenerationBudget(candidate_count=32),
            qd_enabled=False,
        )
        fleet_rows[str(fleet_size)] = {
            "start_pose_ids": list(episode.agent_start_pose_ids),
            "audit": audit_candidate_richness(
                episode.public_spec, catalogue, candidates
            ).as_dict(),
        }

    baseline_rows: dict[str, object] = {}
    centre_episode = episodes[4]
    for index, baseline_id in enumerate(executable_baseline_ids()):
        candidates = generate_baseline_candidates(
            baseline_id=baseline_id,
            episode=centre_episode,
            catalogue=catalogue,
            seed=args.candidate_seed + 100 + index,
            candidate_count=32,
        )
        baseline_rows[baseline_id] = audit_candidate_richness(
            centre_episode.public_spec, catalogue, candidates
        ).as_dict()

    payload = {
        "schema": "md-qd-swarm.qd-richness-pilot",
        "formal": False,
        "formal_blocker": "requires native N1/N2 admission and realised N4/N5 receipts",
        "scenario_hash": scenario.scenario_hash,
        "catalogue_hash": catalogue.content_hash,
        "planning_catalogue_source": (
            "native-geometry-scan" if native_scan is not None else "cpu-contract-fixture"
        ),
        "target_distribution": (
            distribution_diagnostics(manifest).as_dict() if manifest is not None else None
        ),
        "fleets": fleet_rows,
        "baselines": baseline_rows,
    }
    if native_scan is not None:
        native_rows: dict[str, object] = {}
        native_conditions = (
            ("dispersed", "balanced-3d", "low", 0, 0.0, 0.0),
            # Match the frozen mixed:32 native override.  The former 4 m,
            # four-cluster arm is under-capacity on the City-Lite scan.
            ("mixed", "balanced-3d", "medium", 8, 6.0, 0.5),
            ("clustered", "high-access", "high", 4, 6.0, 1.0),
        )
        for index, condition in enumerate(native_conditions):
            pattern, profile, occlusion, cluster_count, radius, fraction = condition
            scenario_identity = hashlib.sha256(
                f"native-richness:{args.scenario_seed}:{pattern}:{profile}:{occlusion}".encode()
            ).hexdigest()
            condition_key = f"{pattern}:{profile}:{occlusion}"
            try:
                targets = generate_native_targets(
                    native_scan,
                    scenario_hash=scenario_identity,
                    target_count=32,
                    seed=args.scenario_seed + index,
                    spatial_pattern=pattern,
                    vertical_profile=profile,
                    occlusion=occlusion,
                    cluster_count=cluster_count,
                    cluster_radius_m=radius,
                    cluster_fraction=fraction,
                )
            except NativeEvidenceError as exc:
                # Capacity is part of benchmark calibration.  A legal scan may
                # be unable to support a requested pattern/occlusion/count;
                # record that boundary instead of aborting the entire pilot or
                # silently lowering clearance/separation.
                native_rows[condition_key] = {
                    "status": "capacity-failure",
                    "formal": False,
                    "admitted": False,
                    "target_count": 32,
                    "spatial_pattern": pattern,
                    "vertical_profile": profile,
                    "occlusion": occlusion,
                    "error": str(exc),
                }
                continue
            native_rows[condition_key] = {
                "status": "ok",
                **audit_native_target_richness(native_scan, targets).as_dict(),
            }
        payload["native_target_distributions"] = native_rows
    sha256 = write_json_atomic(args.output, payload)
    print(json.dumps({"output": str(args.output), "sha256": sha256}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
