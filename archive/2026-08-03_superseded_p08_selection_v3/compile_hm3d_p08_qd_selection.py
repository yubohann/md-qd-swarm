"""Compile one immutable no-QD/planned-QD/realised-QD P08 selection artifact.

The result is intentionally separate from Isaac execution.  It binds selection
to the frozen public plan and uses only completed train receipts as QD history.
The runner will reject a hand-written or mismatched artifact.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.evaluation.hm3d_exploration_plan import (
    PublicExplorationExecutionPlan,  # noqa: E402
)
from aerocity_method.evaluation.hm3d_p08_qd_selection import (  # noqa: E402
    compile_p08_qd_selection,
    pair_contract_for_plan,
)


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _plan(path: Path) -> PublicExplorationExecutionPlan:
    payload = _read(path)
    fields = {
        "schema_version",
        "plan_id",
        "scene_id",
        "episode_id",
        "decision_duration_s",
        "candidates",
    }
    if not fields.issubset(payload):
        raise ValueError("public plan lacks core fields")
    plan = PublicExplorationExecutionPlan.from_dict({name: payload[name] for name in fields})
    if payload.get("plan_sha256") is not None and payload["plan_sha256"] != plan.digest:
        raise ValueError("public plan hash does not match its core fields")
    return plan


def _write_new(path: Path, payload: dict[str, object]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite immutable QD selection: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--strategy", choices=("no_qd", "planned_qd", "realised_qd"), required=True)
    parser.add_argument("--selection-partition", choices=("train", "validation"), required=True)
    parser.add_argument("--random-key", type=int, required=True)
    parser.add_argument(
        "--train-history",
        type=Path,
        action="append",
        default=[],
        help="Completed v3 train P07 JSON. Required by planned-QD and realised-QD.",
    )
    parser.add_argument(
        "--warmup-candidate-id",
        help=(
            "Train-only receipt-coverage calibration. It may force one legal public candidate "
            "only for the no-QD branch and is recorded as warmup_only."
        ),
    )
    parser.add_argument(
        "--warmup-coverage",
        action="store_true",
        help=(
            "Train-only no-QD calibration: deterministically choose a legal public candidate "
            "from the least-covered planned-intent cell. This gathers real receipts only."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.strategy != "no_qd" and not args.train_history:
        raise ValueError("planned-QD and realised-QD require immutable train receipt history")
    if args.warmup_candidate_id is not None and args.warmup_coverage:
        raise ValueError("choose either --warmup-candidate-id or --warmup-coverage")
    if (args.warmup_candidate_id is not None or args.warmup_coverage) and (
        args.strategy != "no_qd" or args.selection_partition != "train"
    ):
        raise ValueError("QD warmup is restricted to train no_qd")
    plan = _plan(args.plan.expanduser().resolve())
    history = tuple(_read(path.expanduser().resolve()) for path in args.train_history)
    artifact = compile_p08_qd_selection(
        plan,
        strategy=args.strategy,
        pair_contract=pair_contract_for_plan(
            plan,
            selection_partition=args.selection_partition,
            random_key=args.random_key,
        ),
        history_records=history,
        warmup_candidate_id=args.warmup_candidate_id,
        warmup_coverage=args.warmup_coverage,
    )
    output = args.output.expanduser().resolve()
    _write_new(output, artifact.to_dict())
    print(
        json.dumps(
            {
                "status": artifact.status,
                "strategy": artifact.strategy,
                "selected_candidate_id": artifact.selected_candidate_id,
                "warmup_only": artifact.warmup_only,
                "output": str(output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
