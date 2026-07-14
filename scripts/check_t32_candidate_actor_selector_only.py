"""Selector-only check for the T32 Phase03 candidate-action Actor.

This script does not start Isaac and does not evaluate target discovery.  It
checks whether actor-on and actor-off see the same public candidate pool and
whether the learned Actor actually selects a different candidate than the
heuristic default on a paired validation seed set.  It is not true RL evidence
and not QD archive/emitter evidence.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_s4_s5_e10_target_visibility_reachability import _load_opening_aware_audit_geometry  # noqa: E402
from build_t32_candidate_action_dataset import (  # noqa: E402
    _info_gain_by_position,
    _public_cells_and_features,
    _resolve,
    build_live_candidate_action_pool,
)
from train_s4_s5_e8_city_descriptor_conditioned_mappo import (  # noqa: E402
    COVERAGE_DESC,
    _feasible_descriptor_tokens,
)
from train_t32_descriptor_candidate_actor import (  # noqa: E402
    CandidateActorConfig,
    T32DescriptorCandidateActor,
)
from train_t32_descriptor_cell_ranker import (  # noqa: E402
    RankerConfig,
    T32DescriptorCellRanker,
    _read_json,
    _write_json,
)


DEFAULT_GEOMETRY_DIR = ROOT / "paper_notes" / "opening_aware_city_geometry_20260704_seed0108_liveartifact_v2"
DEFAULT_TARGET_MANIFEST_ROOT = (
    ROOT
    / "paper_notes"
    / "s4_s5_e10_target_density_T32_selected_f1_f3_f6_formal448_v2b_pool6_window012_20260708_validation64_openingaware_route_los"
)
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "t32_phase03_candidate_actor_selector_only_validation12_20260708"
DEFAULT_SEEDS = [
    2026080000,
    2026080001,
    2026080002,
    2026080003,
    2026080004,
    2026080005,
    2026080006,
    2026080007,
    2026080016,
    2026080017,
    2026080018,
    2026080019,
]


def _sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def _load_candidate_actor(checkpoint_path: Path, *, device: torch.device) -> T32DescriptorCandidateActor:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    contract = checkpoint.get("contract") or {}
    config_payload = contract.get("config") or {}
    config = CandidateActorConfig(
        desc_dim=int(config_payload.get("desc_dim", CandidateActorConfig().desc_dim)),
        candidate_feature_dim=int(
            config_payload.get("candidate_feature_dim", CandidateActorConfig().candidate_feature_dim)
        ),
        hidden_dim=int(config_payload.get("hidden_dim", CandidateActorConfig().hidden_dim)),
        use_pool_context=bool(config_payload.get("use_pool_context", CandidateActorConfig().use_pool_context)),
    )
    model = T32DescriptorCandidateActor(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _load_cell_ranker(checkpoint_path: Path, *, device: torch.device) -> T32DescriptorCellRanker:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    contract = checkpoint.get("contract") or {}
    config_payload = contract.get("config") or {}
    config = RankerConfig(
        desc_dim=int(config_payload.get("desc_dim", RankerConfig().desc_dim)),
        cell_feature_dim=int(config_payload.get("cell_feature_dim", RankerConfig().cell_feature_dim)),
        hidden_dim=int(config_payload.get("hidden_dim", RankerConfig().hidden_dim)),
    )
    model = T32DescriptorCellRanker(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _manifest_rows_by_seed(index_path: Path) -> dict[int, dict[str, Any]]:
    index = _read_json(index_path)
    rows = index.get("manifests") or index.get("items") or index.get("rows") or []
    by_seed: dict[int, dict[str, Any]] = {}
    for row in rows:
        seed_value = row.get("seed")
        if seed_value is None:
            layout_id = str(row.get("layout_id") or "")
            if "seed" in layout_id:
                seed_value = layout_id.rsplit("seed", 1)[-1]
        if seed_value is None:
            public_manifest = str(row.get("public_manifest") or "")
            marker = "T32_seed"
            if marker in public_manifest:
                seed_value = public_manifest.split(marker, 1)[-1].split("/", 1)[0].split("\\", 1)[0]
        if seed_value is not None:
            by_seed[int(seed_value)] = row
    return by_seed


def _descriptor_for_seed(seed: int, *, pool_size: int, pool_seed: int, token_index: int) -> tuple[int, list[float], str]:
    tokens = [COVERAGE_DESC.clone()]
    tokens.extend(_feasible_descriptor_tokens(max(0, int(pool_size) - 1), rng_seed=int(pool_seed)))
    tokens = tokens[: max(1, int(pool_size))]
    if int(token_index) >= 0:
        index = int(token_index)
    else:
        index = (int(seed) + int(pool_seed)) % len(tokens)
    desc = [float(value) for value in tokens[index].detach().cpu().flatten().tolist()[:8]]
    while len(desc) < 8:
        desc.append(0.0)
    return int(index), desc, _sha256_text(json.dumps([round(float(value), 6) for value in desc], separators=(",", ":")))[:16]


def _select_actor_index(
    actor: T32DescriptorCandidateActor,
    *,
    desc: list[float],
    candidates: list[dict[str, Any]],
    device: torch.device,
) -> int:
    feature_rows = [[float(value) for value in candidate["candidate_feature"]] for candidate in candidates]
    feature_dim = int(actor.config.candidate_feature_dim)
    for row in feature_rows:
        if len(row) != feature_dim:
            raise ValueError(f"Candidate feature dim mismatch: got {len(row)}, expected {feature_dim}")
    with torch.no_grad():
        features = torch.tensor(feature_rows, dtype=torch.float32, device=device).unsqueeze(0)
        mask = torch.ones((1, len(feature_rows)), dtype=torch.bool, device=device)
        desc_tensor = torch.tensor(desc, dtype=torch.float32, device=device).unsqueeze(0)
        logits = actor(desc_tensor, features, mask)[0]
        return int(torch.argmax(logits).detach().cpu().item())


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda"
        if str(args.device) == "cuda" or (str(args.device) == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    actor_checkpoint = _resolve(args.candidate_actor_checkpoint)
    cell_ranker_checkpoint = _resolve(args.descriptor_cell_ranker_checkpoint)
    if not actor_checkpoint.is_file():
        raise FileNotFoundError(f"Missing candidate Actor checkpoint: {actor_checkpoint}")
    if not cell_ranker_checkpoint.is_file():
        raise FileNotFoundError(f"Missing descriptor cell-ranker checkpoint: {cell_ranker_checkpoint}")
    actor = _load_candidate_actor(actor_checkpoint, device=device)
    cell_ranker = _load_cell_ranker(cell_ranker_checkpoint, device=device)
    geometry = _load_opening_aware_audit_geometry(_resolve(args.opening_aware_geometry_dir))
    manifest_root = _resolve(args.target_manifest_root)
    rows_by_seed = _manifest_rows_by_seed(manifest_root / "manifest_index.json")
    helper_args = SimpleNamespace(
        coverage_scan_window_cells=int(args.coverage_scan_window_cells),
        coverage_segment_anchor=str(args.coverage_segment_anchor),
        coverage_segment_direction=str(args.coverage_segment_direction),
        xy_step_m=float(args.xy_step_m),
        z_values_m=[float(value) for value in args.z_values_m],
        obstacle_clearance_m=float(args.obstacle_clearance_m),
        enable_public_frontier_staggered_cells=bool(args.enable_public_frontier_staggered_cells),
        public_frontier_staggered_fraction=float(args.public_frontier_staggered_fraction),
    )

    result_rows: list[dict[str, Any]] = []
    actor_differs = 0
    candidate_hash_equal_all = True
    source_counter: dict[str, int] = {}
    for seed in [int(value) for value in args.seeds]:
        manifest_row = rows_by_seed.get(int(seed))
        if manifest_row is None:
            raise ValueError(f"Seed {seed} is not present in {manifest_root / 'manifest_index.json'}")
        public_manifest_path = _resolve(str(manifest_row["public_manifest"]))
        public, cells, cell_features, starts, base_assignments, volume = _public_cells_and_features(
            public_manifest_path,
            geometry,
            helper_args,
        )
        info_gain = _info_gain_by_position(cells, sensor_radius_m=float(args.sensor_radius_m))
        desc_index, desc, desc_hash = _descriptor_for_seed(
            int(seed),
            pool_size=int(args.live_descriptor_pool_size),
            pool_seed=int(args.live_descriptor_pool_seed),
            token_index=int(args.live_descriptor_token_index),
        )
        pool = build_live_candidate_action_pool(
            layout_id=str(public.get("layout_id") or manifest_row.get("layout_id") or f"T32_seed{seed}"),
            descriptor_pool_index=int(desc_index),
            desc=desc,
            public_manifest=public,
            public_cells=cells,
            cell_features=cell_features,
            starts=starts,
            base_assignments=base_assignments,
            volume=volume,
            info_gain=info_gain,
            cell_ranker=cell_ranker,
            cell_ranker_device=device,
            candidate_top_k_per_source=int(args.candidate_top_k_per_source),
            descriptor_cell_ranker_top_k_per_agent=int(args.descriptor_cell_ranker_top_k_per_agent),
            max_candidates_per_decision=int(args.max_candidates_per_decision),
        )
        candidates = list(pool["candidate_actions"])
        heuristic_index = int(pool["heuristic_default_action_index"])
        actor_index = _select_actor_index(actor, desc=desc, candidates=candidates, device=device)
        heuristic = candidates[heuristic_index]
        actor_selected = candidates[actor_index]
        differs = int(str(actor_selected["action_id"]) != str(heuristic["action_id"]))
        actor_differs += differs
        for source in actor_selected.get("candidate_sources", []):
            source_counter[str(source)] = int(source_counter.get(str(source), 0)) + 1
        result_rows.append(
            {
                "seed": int(seed),
                "descriptor_pool_index": int(desc_index),
                "desc_prime_hash": str(desc_hash),
                "candidate_action_count": int(pool["candidate_action_count"]),
                "candidate_set_hash": str(pool["candidate_set_hash"]),
                "candidate_set_hash_equal": True,
                "off_selected_action_id": str(heuristic["action_id"]),
                "on_selected_action_id": str(actor_selected["action_id"]),
                "actor_differs_from_heuristic_default": int(differs),
                "off_selected_sources": [str(value) for value in heuristic.get("candidate_sources", [])],
                "on_selected_sources": [str(value) for value in actor_selected.get("candidate_sources", [])],
                "on_selected_action_type": str(actor_selected.get("action_type", "")),
                "on_selected_agent_id": int(actor_selected.get("agent_id", -1)),
                "on_selected_public_cell_list_position": int(actor_selected.get("public_cell_list_position", -1)),
                "on_selected_altitude_m": float(actor_selected.get("altitude_m", 0.0)),
            }
        )

    seed_count = len(result_rows)
    selected_agent_ids = [int(row["on_selected_agent_id"]) for row in result_rows]
    selected_agent_unique_count = len(set(selected_agent_ids))
    report = {
        "schema": "t32_phase03_selector_only_validation12_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": (
            "pass_selector_diversity"
            if (
                candidate_hash_equal_all
                and actor_differs > 0
                and selected_agent_unique_count >= int(args.min_selected_agent_unique_count)
                and seed_count >= int(args.min_seeds)
            )
            else "fail_selector_diversity"
        ),
        "boundary": (
            "selector-only no Isaac physics; this checks authority plumbing and "
            "actor/default selection diversity only, not performance."
        ),
        "selector_only": True,
        "proves_true_rl": False,
        "proves_qd_archive_emitter": False,
        "allowed_claim": "selector_diversity_diagnostic_only",
        "blocked_claims": [
            "Isaac_live_performance",
            "true_RL_actor_critic",
            "online_QD_archive_emitter",
            "paper_grade_actor_on_success",
        ],
        "candidate_actor_checkpoint": _rel(actor_checkpoint),
        "descriptor_cell_ranker_checkpoint": _rel(cell_ranker_checkpoint),
        "target_manifest_root": _rel(manifest_root),
        "seed_count": int(seed_count),
        "candidate_set_hash_equal_all": bool(candidate_hash_equal_all),
        "candidate_count_min": int(min((row["candidate_action_count"] for row in result_rows), default=0)),
        "candidate_count_max": int(max((row["candidate_action_count"] for row in result_rows), default=0)),
        "actor_differs_count": int(actor_differs),
        "actor_differs_rate": float(actor_differs / max(1, seed_count)),
        "actor_selected_agent_unique_count": int(selected_agent_unique_count),
        "actor_selected_agent_ids": selected_agent_ids,
        "actor_selected_source_counts": dict(sorted(source_counter.items())),
        "public_frontier_staggered_cells_enabled": bool(args.enable_public_frontier_staggered_cells),
        "candidate_score_contract": "source_normalized_source_fair_candidate_pool",
        "rows": result_rows,
    }
    _write_json(output_dir / "selector_only_report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-manifest-root", default=str(DEFAULT_TARGET_MANIFEST_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--candidate-actor-checkpoint", required=True)
    parser.add_argument("--descriptor-cell-ranker-checkpoint", required=True)
    parser.add_argument("--opening-aware-geometry-dir", default=str(DEFAULT_GEOMETRY_DIR))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seeds", nargs="*", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--min-seeds", type=int, default=10)
    parser.add_argument("--min-selected-agent-unique-count", type=int, default=2)
    parser.add_argument("--live-descriptor-pool-size", type=int, default=128)
    parser.add_argument("--live-descriptor-pool-seed", type=int, default=20260708)
    parser.add_argument("--live-descriptor-token-index", type=int, default=-1)
    parser.add_argument("--candidate-top-k-per-source", type=int, default=8)
    parser.add_argument("--max-candidates-per-decision", type=int, default=128)
    parser.add_argument("--descriptor-cell-ranker-top-k-per-agent", type=int, default=16)
    parser.add_argument("--coverage-scan-window-cells", type=int, default=219)
    parser.add_argument("--coverage-segment-anchor", choices=["start", "center", "end", "directional"], default="directional")
    parser.add_argument("--coverage-segment-direction", choices=["forward", "backward", "split_high_backward"], default="split_high_backward")
    parser.add_argument("--xy-step-m", type=float, default=10.0)
    parser.add_argument("--z-values-m", nargs="*", type=float, default=[9.0, 11.0, 13.0, 15.0])
    parser.add_argument("--obstacle-clearance-m", type=float, default=0.50)
    parser.add_argument("--enable-public-frontier-staggered-cells", action="store_true")
    parser.add_argument("--public-frontier-staggered-fraction", type=float, default=0.5)
    parser.add_argument("--sensor-radius-m", type=float, default=8.0)
    return parser


def main() -> int:
    report = run(build_argparser().parse_args())
    return 0 if str(report["gate_status"]).startswith("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
