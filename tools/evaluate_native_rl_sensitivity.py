from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from md_qd_swarm.method.rl_probe import (
    config_from_public_rl_probe,
    run_public_rl_probe_case,
)


def _parse_ints(value: str) -> tuple[int, ...]:
    values = tuple(int(item) for item in value.split(",") if item.strip())
    if not values or any(item < 1 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def _load_native_evidence(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    diagnostic = payload["evidence"]["execution_evidence"][
        "native_online_update_diagnostic"
    ]
    probe = diagnostic.get("public_rl_probe")
    if not isinstance(probe, dict):
        raise ValueError("native result does not contain a public_rl_probe")
    return diagnostic, probe


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Replay one public native receipt across controlled RB-SF-SAC settings."
    )
    parser.add_argument("result", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=_parse_ints, default=(1, 4, 8, 16, 32))
    parser.add_argument("--seed-count", type=int, default=3)
    args = parser.parse_args()
    if args.seed_count < 1:
        parser.error("--seed-count must be positive")

    native_diagnostic, probe = _load_native_evidence(args.result)
    base = config_from_public_rl_probe(probe)
    native_seed = int(
        probe["update_request"]["selection_request"]["policy_seed"]
    )
    seeds = tuple(native_seed + offset for offset in range(args.seed_count))
    cases: list[tuple[str, Any, int, str]] = []
    for _seed in seeds:
        for steps in args.steps:
            cases.append(("step_sweep", base, steps, "native"))
        for learning_rate in (1e-3, 3e-3):
            cases.append(
                (
                    f"learning_rate_{learning_rate:g}",
                    replace(base, learning_rate=learning_rate),
                    8,
                    "native",
                )
            )
        for projection_weight in (1.0, 5.0):
            cases.append(
                (
                    f"projection_{projection_weight:g}",
                    replace(base, policy_projection_weight=projection_weight),
                    8,
                    "native",
                )
            )
        for hidden_dim in (64, 256):
            cases.append(
                (
                    f"hidden_{hidden_dim}",
                    replace(base, hidden_dim=hidden_dim),
                    8,
                    "native",
                )
            )
        for outcome_mode in ("positive", "negative", "unsafe"):
            cases.append((f"outcome_{outcome_mode}", base, 8, outcome_mode))

    results: list[dict[str, Any]] = []
    case_width = len(cases) // len(seeds)
    for index, (case_name, config, steps, outcome_mode) in enumerate(cases):
        seed = seeds[index // case_width]
        result = run_public_rl_probe_case(
            probe,
            config,
            seed=seed,
            update_steps=steps,
            outcome_mode=outcome_mode,
        )
        result["case"] = case_name
        results.append(result)

    reference_before = tuple(native_diagnostic["counterfactual_action_probabilities"])
    reference_after = tuple(native_diagnostic["updated_action_probabilities"])
    exact = next(
        item
        for item in results
        if item["case"] == "step_sweep"
        and item["seed"] == native_seed
        and item["update_steps"] == 1
    )
    reproduction_error = max(
        max(
            abs(first - second)
            for first, second in zip(
                exact["probabilities_before"], reference_before, strict=True
            )
        ),
        max(
            abs(first - second)
            for first, second in zip(
                exact["probabilities_after"], reference_after, strict=True
            )
        ),
    )
    summary = {
        "schema": "md-qd-swarm.native-rl-sensitivity.v1",
        "source_result": str(args.result.resolve()),
        "probe_sha256": probe["probe_sha256"],
        "native_seed": native_seed,
        "seed_count": len(seeds),
        "case_count": len(results),
        "exact_native_reproduction_max_abs_error": reproduction_error,
        "exact_native_reproduction_pass": reproduction_error <= 1e-7,
        "argmax_change_count": sum(bool(item["argmax_changed"]) for item in results),
        "maximum_policy_total_variation_distance": max(
            item["policy_total_variation_distance"] for item in results
        ),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "results"}))
    return 0 if summary["exact_native_reproduction_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
