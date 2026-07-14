"""Fail-fast guard for T32 candidate-actor checkpoint feature compatibility.

This prevents a costly false experiment where actor_on is enabled but the
checkpoint expects an older candidate feature dimension than the live
candidate-action pool currently emits.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from build_t32_candidate_action_dataset import SOURCES, _feature_names, _resolve  # noqa: E402


DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "t32_candidate_actor_feature_compat_guard_20260710"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-actor-checkpoint", required=True)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    checkpoint_path = _resolve(str(args.candidate_actor_checkpoint))
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing candidate actor checkpoint: {checkpoint_path}")
    output_dir = Path(str(args.output_dir))
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    contract = checkpoint.get("contract") or {}
    config = contract.get("config") or {}
    checkpoint_feature_dim = int(config.get("candidate_feature_dim", -1) or -1)
    live_feature_names = _feature_names()
    live_feature_dim = int(len(live_feature_names))
    passed = bool(checkpoint_feature_dim == live_feature_dim)
    report = {
        "schema": "md_qd_swarm_t32_candidate_actor_feature_compat_guard_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass" if passed else "fail",
        "candidate_actor_checkpoint": str(checkpoint_path),
        "checkpoint_training_stage": contract.get("training_stage"),
        "checkpoint_allowed_claim": contract.get("allowed_claim"),
        "checkpoint_feature_dim": int(checkpoint_feature_dim),
        "live_feature_dim": int(live_feature_dim),
        "live_feature_name_count": int(live_feature_dim),
        "live_source_count": int(len(SOURCES)),
        "live_feature_names": list(live_feature_names),
        "claim_boundary": [
            "This is a mechanical compatibility guard only.",
            "It does not prove policy quality, RL success, or QD closure.",
            "It only proves whether actor_on can legally read the live candidate-action feature tensor.",
        ],
    }
    _write_json(output_dir / "gate_decision.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
