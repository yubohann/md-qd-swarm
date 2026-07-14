"""Freeze the E10 reward contract before T8/T16 smoke or training.

The output is a paper-note gate, not a training result.  It records the exact
reward config hash that every later live row must report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REWARD_CONFIG = ROOT / "configs" / "s4_s5_e10_city_reward_terms_qdac_ipp_target_ladder_20260701.json"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "s4_s5_e10_reward_freeze_20260701"

REQUIRED_POSITIVE_TERMS = {
    "r_discovery_first_detection",
    "r_target_confirmed_arrival",
    "r_post_broadcast_search_continuity",
    "r_altitude_layer_coverage",
    "r_3d_target_approach_after_detection",
    "r_descriptor_landing",
    "r_successor_descriptor_realized_match",
    "r_archive_cell_novelty",
}

REQUIRED_PENALTY_TERMS = {
    "p_contact_hard_fail",
    "p_obstacle_clearance_violation",
    "p_inter_drone_separation_violation",
    "p_out_of_bounds_hard_fail",
    "p_duplicate_public_cell_assignment",
    "p_duplicate_target_chasing_after_broadcast",
    "p_hidden_target_coordinate_leak",
    "p_single_descriptor_token_training",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def freeze(reward_config: Path, output_dir: Path) -> dict[str, Any]:
    config = _read_json(reward_config)
    positive = set((config.get("positive_terms") or {}).keys())
    penalties = set((config.get("penalty_terms") or {}).keys())
    logging_fields = set(config.get("logging_required_fields") or [])
    target_counts = sorted(int(v) for v in config.get("target_counts") or [])

    checks = {
        "reward_config_exists": reward_config.is_file(),
        "schema_is_e10_target_ladder": str(config.get("schema")) == "md_qd_swarm_s4_s5_e10_city_qdac_ipp_target_ladder_reward_terms_v1",
        "agent_count_8": int(config.get("agent_count") or 0) == 8,
        "target_counts_4_8_16_or_optional_32": target_counts in ([4, 8, 16], [4, 8, 16, 32]),
        "weights_frozen_before_t8_t16_smoke": bool(config.get("reward_weights_frozen_before_t8_t16_smoke")),
        "formal_rows_must_record_hash": bool(config.get("formal_rows_must_record_reward_config_sha256")),
        "train_eval_split_required": bool(config.get("train_eval_target_layout_split_required")),
        "hidden_target_coordinates_forbidden_before_detection": bool(
            config.get("hidden_target_coordinates_forbidden_before_legal_detection")
        ),
        "per_step_logging_required": bool(config.get("reward_components_must_be_logged_per_step")),
        "per_episode_logging_required": bool(config.get("reward_components_must_be_logged_per_episode")),
        "total_reward_alone_invalid": bool(config.get("total_reward_without_component_log_is_invalid")),
        "successor_descriptor_targets_realized_behavior": config.get("successor_descriptor_target")
        == "realized_behavior_descriptor",
        "required_positive_terms_present": REQUIRED_POSITIVE_TERMS.issubset(positive),
        "required_penalty_terms_present": REQUIRED_PENALTY_TERMS.issubset(penalties),
        "logging_fields_cover_required_terms": (REQUIRED_POSITIVE_TERMS | REQUIRED_PENALTY_TERMS | {"total_reward"}).issubset(
            logging_fields
        ),
    }
    hard_failures = [name for name, ok in checks.items() if not ok]
    status = "pass_reward_freeze" if not hard_failures else "fail_reward_freeze"

    report = {
        "schema": "md_qd_swarm_s4_s5_e10_reward_freeze_gate_v1",
        "change_id": "s4_s5_e10_reward_freeze_20260701",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": status,
        "hard_failures": hard_failures,
        "reward_config": str(reward_config),
        "reward_config_sha256": _sha256(reward_config),
        "target_counts": target_counts,
        "gate_checks": checks,
        "paper_boundary": (
            "This only freezes the reward contract and hash. It does not prove "
            "T8/T16 training, safety, descriptor causality, or baseline wins."
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "gate_decision.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    (output_dir / "reward_config.sha256").write_text(report["reward_config_sha256"] + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reward-config", type=Path, default=DEFAULT_REWARD_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    report = freeze(args.reward_config, args.output_dir)
    print(json.dumps({k: report[k] for k in ["gate_status", "hard_failures", "reward_config_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
