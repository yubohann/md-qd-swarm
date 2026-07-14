"""Registered clustered statistics for the C2b confirmatory useful-slate study.

The confirmatory design has two scenario-cell deltas for each base seed.  The
base seed is the independent unit: resampling must retain its G0T1/G1T1 pair,
and the two scenario claims must be reported and corrected separately.  This
module intentionally contains no live-runner, target, candidate, or outcome
file I/O so it can be unit-tested before a confirmatory C2b study is launched.
"""

from __future__ import annotations

import itertools
import math
import random
import statistics
from typing import Iterable, Mapping, Sequence


def _finite(value: float | int) -> float:
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"non-finite C2b delta: {value!r}")
    return numeric


def validate_paired_clusters(
    clusters: Mapping[int, Mapping[str, float | int]],
    *,
    required_scenarios: Sequence[str],
) -> dict[int, dict[str, float]]:
    """Return a normalized, complete base-seed cluster mapping or fail closed."""

    expected = tuple(str(value) for value in required_scenarios)
    if len(expected) != 2 or len(set(expected)) != 2:
        raise ValueError("C2b confirmatory statistics require exactly two distinct scenario cells")
    normalized: dict[int, dict[str, float]] = {}
    for raw_seed, raw_values in clusters.items():
        seed = int(raw_seed)
        values = dict(raw_values)
        if set(values) != set(expected):
            raise ValueError(
                f"base seed {seed} must have exactly the paired scenario deltas {expected}; "
                f"observed={sorted(values)}"
            )
        normalized[seed] = {scenario: _finite(values[scenario]) for scenario in expected}
    if not normalized:
        raise ValueError("C2b confirmatory statistics require at least one complete base-seed cluster")
    return normalized


def cluster_bootstrap_scenario_mean_ci(
    clusters: Mapping[int, Mapping[str, float | int]],
    *,
    required_scenarios: Sequence[str],
    samples: int,
    seed: int,
    confidence_level: float,
) -> dict[str, tuple[float, float]]:
    """Bootstrap scenario means by resampling complete base-seed clusters.

    Each draw samples base seeds once and uses that same sampled seed sequence
    for *both* scenario cells.  The returned CIs are therefore scenario
    specific, while the paired cluster structure is preserved for subsequent
    joint reporting and multiple-comparison correction.
    """

    normalized = validate_paired_clusters(clusters, required_scenarios=required_scenarios)
    if samples <= 0:
        raise ValueError("bootstrap samples must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be in (0, 1)")
    scenario_names = tuple(str(value) for value in required_scenarios)
    seed_values = sorted(normalized)
    rng = random.Random(int(seed))
    draws: dict[str, list[float]] = {scenario: [] for scenario in scenario_names}
    for _ in range(int(samples)):
        sampled = [rng.choice(seed_values) for _ in seed_values]
        for scenario in scenario_names:
            draws[scenario].append(
                statistics.fmean(normalized[base_seed][scenario] for base_seed in sampled)
            )
    lower_q = (1.0 - confidence_level) / 2.0
    upper_q = 1.0 - lower_q
    return {
        scenario: (_quantile(draws[scenario], lower_q), _quantile(draws[scenario], upper_q))
        for scenario in scenario_names
    }


def one_sided_exact_sign_flip_mean_gt_zero(values: Iterable[float | int]) -> float:
    """Exact sign-flip p-value for a positive mean under symmetric null errors."""

    values_list = [_finite(value) for value in values]
    if not values_list:
        raise ValueError("exact sign-flip test requires at least one value")
    if len(values_list) > 20:
        raise ValueError("exact sign-flip test is intentionally capped at 20 clusters")
    observed = statistics.fmean(values_list)
    # The alternative is mean > 0.  If the observed effect is non-positive it
    # cannot reject a positive-effect null; returning one avoids a misleading
    # tail calculation and makes the fail-closed decision explicit.
    if observed <= 0.0:
        return 1.0
    exceedances = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(values_list)):
        total += 1
        randomized_mean = statistics.fmean(sign * value for sign, value in zip(signs, values_list))
        if randomized_mean >= observed - 1e-12:
            exceedances += 1
    return exceedances / total


def holm_reject(p_values: Mapping[str, float], *, alpha: float) -> dict[str, bool]:
    """Holm step-down rejection indicators for the named preregistered family."""

    if not 0.0 < alpha < 1.0:
        raise ValueError("Holm alpha must be in (0, 1)")
    normalized = {str(name): _finite(value) for name, value in p_values.items()}
    if not normalized:
        raise ValueError("Holm correction requires at least one p-value")
    if any(value < 0.0 or value > 1.0 for value in normalized.values()):
        raise ValueError("Holm p-values must be in [0, 1]")
    ordered = sorted(normalized.items(), key=lambda item: (item[1], item[0]))
    result = {name: False for name in normalized}
    for index, (name, p_value) in enumerate(ordered):
        threshold = alpha / (len(ordered) - index)
        if p_value <= threshold:
            result[name] = True
        else:
            break
    return result


def confirmatory_clustered_statistics(
    clusters: Mapping[int, Mapping[str, float | int]],
    *,
    required_scenarios: Sequence[str],
    bootstrap_samples: int,
    bootstrap_seed: int,
    confidence_level: float,
    holm_alpha: float,
) -> dict[str, object]:
    """Compute preregistered per-scenario clustered CIs and Holm tests.

    No pooled 24-cell interval is emitted.  Consumers must separately apply
    the registered median/positive-fraction/safety gates to each scenario.
    """

    normalized = validate_paired_clusters(clusters, required_scenarios=required_scenarios)
    names = tuple(str(value) for value in required_scenarios)
    cis = cluster_bootstrap_scenario_mean_ci(
        normalized,
        required_scenarios=names,
        samples=bootstrap_samples,
        seed=bootstrap_seed,
        confidence_level=confidence_level,
    )
    p_values = {
        scenario: one_sided_exact_sign_flip_mean_gt_zero(
            normalized[base_seed][scenario] for base_seed in sorted(normalized)
        )
        for scenario in names
    }
    holm = holm_reject(p_values, alpha=holm_alpha)
    return {
        "independent_unit": "paired_base_seed_cluster",
        "base_seed_count": len(normalized),
        "base_seeds": sorted(normalized),
        "scenario_results": {
            scenario: {
                "mean_delta": statistics.fmean(
                    normalized[base_seed][scenario] for base_seed in sorted(normalized)
                ),
                "cluster_bootstrap_ci": {
                    "confidence_level": confidence_level,
                    "lower": cis[scenario][0],
                    "upper": cis[scenario][1],
                    "samples": int(bootstrap_samples),
                    "seed": int(bootstrap_seed),
                },
                "one_sided_exact_sign_flip_p_value": p_values[scenario],
                "holm_reject": holm[scenario],
            }
            for scenario in names
        },
        "multiple_comparison": {
            "procedure": "Holm",
            "alpha": holm_alpha,
            "family": list(names),
        },
        "pooled_cell_row_ci_emitted": False,
        "claim_boundary": (
            "This routine validates clustered statistical computation only. It does not check "
            "C2b execution lineage, safety, action membership, or any training unlock."
        ),
    }


def _quantile(values: Sequence[float], quantile: float) -> float:
    if not values:
        raise ValueError("cannot compute a quantile of an empty sample")
    ordered = sorted(values)
    location = (len(ordered) - 1) * quantile
    low = int(math.floor(location))
    high = int(math.ceil(location))
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (location - low)
