"""CPU-only smoke for the pre-registered C2b confirmatory cluster statistics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.c2b_confirmatory_statistics import (  # noqa: E402
    confirmatory_clustered_statistics,
    holm_reject,
    one_sided_exact_sign_flip_mean_gt_zero,
    validate_paired_clusters,
)


def _write(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "debug" / "t32_c2b_confirmatory_statistics_smoke.json",
    )
    args = parser.parse_args()
    scenarios = ("G0T1", "G1T1")
    clusters = {
        1: {"G0T1": 1.0, "G1T1": 2.0},
        2: {"G0T1": 2.0, "G1T1": 3.0},
        3: {"G0T1": 3.0, "G1T1": 4.0},
        4: {"G0T1": 4.0, "G1T1": 5.0},
    }
    result = confirmatory_clustered_statistics(
        clusters,
        required_scenarios=scenarios,
        bootstrap_samples=400,
        bootstrap_seed=202607112,
        confidence_level=0.95,
        holm_alpha=0.05,
    )
    scenario_results = dict(result["scenario_results"])
    assert result["independent_unit"] == "paired_base_seed_cluster"
    assert result["base_seed_count"] == 4
    assert result["pooled_cell_row_ci_emitted"] is False
    assert set(scenario_results) == set(scenarios)
    assert all(
        dict(scenario_results[name])["cluster_bootstrap_ci"]["seed"] == 202607112
        for name in scenarios
    )
    assert one_sided_exact_sign_flip_mean_gt_zero([1.0] * 4) == 1.0 / 16.0
    assert holm_reject({"G0T1": 0.01, "G1T1": 0.03}, alpha=0.05) == {
        "G0T1": True,
        "G1T1": True,
    }
    try:
        validate_paired_clusters({1: {"G0T1": 1.0}}, required_scenarios=scenarios)
    except ValueError:
        incomplete_cluster_rejected = True
    else:
        incomplete_cluster_rejected = False
    assert incomplete_cluster_rejected
    payload: dict[str, object] = {
        "schema": "md_qd_swarm_t32_c2b_confirmatory_statistics_smoke_v1",
        "passed": True,
        "checks": {
            "paired_cluster_unit": True,
            "scenario_specific_ci": True,
            "no_pooled_ci": True,
            "exact_sign_flip": True,
            "holm": True,
            "incomplete_cluster_rejected": incomplete_cluster_rejected,
        },
        "claim_boundary": "Synthetic CPU-only statistics smoke; no C2b live outcome, gate, or retraining permission is evaluated.",
    }
    _write(args.output, payload)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
