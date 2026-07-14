"""CPU-only verification of the City-only C3 U500 return contract."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.closed_loop_labels import ReturnWeights, score_closed_loop_return


FORCED_RUNNER = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
SCHEMA = "md_qd_swarm_t32_c3_u500_return_contract_smoke_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, object]:
    path = path.resolve()
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _write_new(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(rendered)
        handle.flush()
        os.fsync(handle.fileno())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT.resolve()) or output.drive.lower() == "f:":
        parser.error("--output must be project-local and outside F:")

    weights = ReturnWeights(
        confirmed_u120=0.0,
        confirmed_u220=0.0,
        confirmed_u440=0.0,
        confirmed_u500=2.0,
        aurc_confirmed=0.02,
        qd_score=0.0,
        duplicate_coverage=0.0,
    )
    common = {
        "delta_confirmed_by_budget": {"U120": 99.0, "U220": 99.0, "U440": 99.0, "U500": 3.0},
        "delta_aurc_confirmed": 10.0,
        "delta_qd_score": 123.0,
        "duplicate_coverage_delta": 9.0,
        "missed_target_delta": 0.0,
        "route_executed": True,
        "safety_fail": False,
        "hidden_leakage": False,
        "weights": weights,
    }
    primary_score = score_closed_loop_return(**common)
    safety_score = score_closed_loop_return(**{**common, "safety_fail": True})
    runner_source = FORCED_RUNNER.read_text(encoding="utf-8-sig")
    checks = {
        "u500_is_primary_confirmed_term": abs(primary_score - 6.2) < 1e-9,
        "short_horizon_confirmed_terms_are_zero_weight": weights.confirmed_u120 == weights.confirmed_u220 == weights.confirmed_u440 == 0.0,
        "qd_and_f6_are_zero_weight": weights.qd_score == weights.duplicate_coverage == 0.0,
        "safety_penalty_remains_active": abs(safety_score - (primary_score - weights.safety_failure)) < 1e-9,
        "forced_runner_emits_u500_metric": '"confirmed@U500"' in runner_source,
        "forced_runner_accepts_u500_contract": "t32_c3_primary_long_horizon_u500_return_v1" in runner_source,
    }
    payload: dict[str, object] = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entrypoint": _binding(Path(__file__)),
        "forced_runner": _binding(FORCED_RUNNER),
        "return_contract": "t32_c3_primary_long_horizon_u500_return_v1",
        "weights": {
            "confirmed_u120": weights.confirmed_u120,
            "confirmed_u220": weights.confirmed_u220,
            "confirmed_u440": weights.confirmed_u440,
            "confirmed_u500": weights.confirmed_u500,
            "aurc_confirmed": weights.aurc_confirmed,
            "qd_score": weights.qd_score,
            "duplicate_coverage": weights.duplicate_coverage,
        },
        "synthetic_scores": {"primary": primary_score, "safety_failure": safety_score},
        "checks": checks,
        "isaac_started": False,
        "long_rollout_started": False,
        "gate_status": "pass_c3_u500_return_contract_smoke" if all(checks.values()) else "fail_c3_u500_return_contract_smoke",
        "claim_boundary": "CPU-only U500 return-contract verification; not a rollout, collection label, C3 training, RL, QD, validation, or blind result.",
    }
    _write_new(output, payload)
    print(json.dumps({"output": str(output), "gate_status": payload["gate_status"], "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
