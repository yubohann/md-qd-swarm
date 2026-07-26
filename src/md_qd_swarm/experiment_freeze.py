"""Fail-closed validation for the five-day experiment freeze."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

REQUIRED_ARMS = ("Q1R1", "Q1R0", "Q0R1", "Q0R0")
REQUIRED_FLEETS = (1, 2, 4, 8)
REQUIRED_TARGET_COUNTS = (8, 16, 24, 32, 48, 64)
REQUIRED_VISIBILITY_PROFILES = ("clear", "haze", "smoke")
FORBIDDEN_EVALUATION_SEEDS = {0, 17, 31, 20260725}
TARGET_GENERATION_FIELDS = (
    "cluster_count",
    "cluster_radius_m",
    "cluster_fraction",
    "min_target_separation_m",
    "minimum_obstacle_clearance_m",
    "max_structure_clearance_m",
    "minimum_local_occupancy",
)
QUALITY_GATE_FIELDS = (
    "minimum_n1_over_n0",
    "minimum_n2_over_n1",
    "minimum_strong_baseline_n5_over_n2",
    "maximum_strong_baseline_n5_over_n2",
    "minimum_validation_q1r1_n5_over_n2",
    "minimum_validation_advantage",
)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _sequence(value: Any, name: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be an array")
    return value


def _positive_integer(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _unit_interval(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    resolved = float(value)
    if not 0.0 <= resolved <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return resolved


def normalized_target_generation(
    design: Mapping[str, Any], spatial_pattern: str, target_count: int
) -> dict[str, Any]:
    """Resolve all N0-affecting generator values before queue identity is built."""
    target_generation = _mapping(design.get("target_generation"), "target_generation")
    patterns = _mapping(target_generation.get("pattern_parameters"), "pattern_parameters")
    if spatial_pattern not in patterns:
        raise ValueError(f"target generation has no parameters for {spatial_pattern}")
    row = dict(_mapping(patterns[spatial_pattern], f"pattern {spatial_pattern}"))
    overrides = _mapping(target_generation.get("condition_overrides", {}), "condition_overrides")
    override_key = f"{spatial_pattern}:{target_count}"
    if override_key in overrides:
        row.update(_mapping(overrides[override_key], f"override {override_key}"))
    for field in (
        "min_target_separation_m",
        "minimum_obstacle_clearance_m",
        "max_structure_clearance_m",
        "minimum_local_occupancy",
    ):
        row[field] = target_generation[field]
    if set(row) != set(TARGET_GENERATION_FIELDS):
        raise ValueError("normalized target generation fields are incomplete or unknown")
    return row


def _unique_integer_seeds(value: Any, name: str) -> tuple[int, ...]:
    seeds = tuple(_sequence(value, name))
    if any(
        not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 for seed in seeds
    ):
        raise ValueError(f"{name} must contain non-negative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{name} contains duplicate seeds")
    return seeds


def canonical_freeze_sha256(payload: Mapping[str, Any]) -> str:
    encoded = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()
    return hashlib.sha256(encoded).hexdigest()


def private_test_seed_commitment(payload: Mapping[str, Any]) -> str:
    """Commit to the complete private payload without exposing blind seeds."""
    return canonical_freeze_sha256(payload)


def validate_private_test_seeds(
    public_freeze: Mapping[str, Any], private_payload: Mapping[str, Any]
) -> tuple[int, ...]:
    split = _mapping(public_freeze.get("splits"), "splits")
    private = _mapping(private_payload, "private test seed file")
    if private.get("split_role") != "test":
        raise ValueError("private seed file must have split_role=test")
    seeds = _unique_integer_seeds(private.get("scenario_seeds"), "private test seeds")
    expected_count = _positive_integer(split.get("blind_test_scenario_count"), "test count")
    if len(seeds) != expected_count:
        raise ValueError("private test seed count does not match public freeze")
    if set(seeds) & FORBIDDEN_EVALUATION_SEEDS:
        raise ValueError("debug seed leaked into blind test")
    expected = str(split.get("blind_test_seed_file_sha256", ""))
    if private_test_seed_commitment(private) != expected:
        raise ValueError("private test seed commitment mismatch")
    train = set(_unique_integer_seeds(split.get("train_scenario_seeds"), "train seeds"))
    validation = set(
        _unique_integer_seeds(split.get("validation_scenario_seeds"), "validation seeds")
    )
    if set(seeds) & (train | validation):
        raise ValueError("blind test seeds overlap train or validation")
    return seeds


def validate_experiment_freeze(payload: Mapping[str, Any]) -> dict[str, int]:
    freeze = _mapping(payload, "experiment freeze")
    if freeze.get("schema") != "md-qd-swarm.five-day-experiment-freeze":
        raise ValueError("unsupported experiment freeze schema")
    window = _mapping(freeze.get("window"), "window")
    start = datetime.fromisoformat(str(window.get("start")))
    deadline = datetime.fromisoformat(str(window.get("deadline")))
    if start.tzinfo is None or deadline.tzinfo is None:
        raise ValueError("freeze window timestamps must include timezone")
    if (deadline - start).total_seconds() != 5 * 24 * 60 * 60:
        raise ValueError("experiment window must be exactly five days")

    authority = _mapping(freeze.get("authority"), "authority")
    if authority.get("repository") != "md_qd_swarm":
        raise ValueError("experiment authority must be this repository")
    if authority.get("external_run_products_are_evidence") is not False:
        raise ValueError("external run products cannot be experiment evidence")
    catalogue_hash = authority.get("catalogue_hash")
    if (
        not isinstance(catalogue_hash, str)
        or len(catalogue_hash) != 64
        or any(character not in "0123456789abcdef" for character in catalogue_hash)
    ):
        raise ValueError("experiment authority catalogue_hash must be a lowercase SHA-256 digest")

    splits = _mapping(freeze.get("splits"), "splits")
    train = _unique_integer_seeds(splits.get("train_scenario_seeds"), "train seeds")
    validation = _unique_integer_seeds(
        splits.get("validation_scenario_seeds"), "validation seeds"
    )
    if len(train) != 5 or len(validation) != 3:
        raise ValueError("freeze requires five train and three validation scenarios")
    if set(train) & set(validation):
        raise ValueError("train and validation seeds overlap")
    if (set(train) | set(validation)) & FORBIDDEN_EVALUATION_SEEDS:
        raise ValueError("debug seed leaked into train or validation")
    test_count = _positive_integer(
        splits.get("blind_test_scenario_count"), "blind test scenario count"
    )
    if test_count != 5:
        raise ValueError("freeze requires five blind-test scenarios")
    commitment = splits.get("blind_test_seed_file_sha256")
    if not isinstance(commitment, str) or len(commitment) != 64:
        raise ValueError("blind test seed file must have a SHA-256 commitment")
    physics_repeats = _positive_integer(
        splits.get("physics_repeats_per_scenario"), "physics repeats"
    )
    if physics_repeats != 2:
        raise ValueError("freeze requires two paired physics repeats per scored scenario")
    if splits.get("blind_test_runs") != 1:
        raise ValueError("blind test must be run exactly once")

    design = _mapping(freeze.get("design"), "design")
    if tuple(design.get("fleet_sizes", ())) != REQUIRED_FLEETS:
        raise ValueError("fleet sizes must be frozen to 1/2/4/8")
    if tuple(design.get("target_counts", ())) != REQUIRED_TARGET_COUNTS:
        raise ValueError("target counts must be frozen to 8/16/24/32/48/64")
    if design.get("candidate_budget") != 32:
        raise ValueError("all method arms must share candidate_budget=32")
    if design.get("three_dimensional_required") is not True:
        raise ValueError("the formal design cannot permit a 2-D fallback")
    if design.get("formal_minimum_altitude_bands") != 3:
        raise ValueError("formal tasks must require at least three altitude bands")
    if tuple(design.get("visibility_profiles", ())) != REQUIRED_VISIBILITY_PROFILES:
        raise ValueError("visibility profiles must be frozen to clear/haze/smoke")
    if design.get("main_visibility_profile") != "haze":
        raise ValueError("the visual-limited main condition must be haze")
    if design.get("stress_visibility_profile") != "smoke":
        raise ValueError("the adverse-visibility stress condition must be smoke")
    center = _mapping(design.get("center_candidate"), "center candidate")
    if center.get("visibility_profile") != design.get("main_visibility_profile"):
        raise ValueError("center candidate must use the main visibility profile")
    visual = _mapping(
        design.get("visual_limited_calibration"), "visual limited calibration"
    )
    if visual.get("status") != "requires-native-multi-target-multi-distance-pilot":
        raise ValueError("visual calibration status must remain fail closed")
    if visual.get("minimum_rgb_contrast") != 0.10:
        raise ValueError("visual calibration RGB contrast threshold must remain 0.10")
    if center.get("minimum_rgb_contrast") != visual.get("minimum_rgb_contrast"):
        raise ValueError("center candidate must use the calibrated RGB contrast threshold")
    if visual.get("same_geometry_route_required") is not True:
        raise ValueError("visual calibration must keep geometry and route fixed")
    if visual.get("confirmation_frames") != 3:
        raise ValueError("visual calibration must use three-frame confirmation")
    if visual.get("minimum_targets_per_distance_bin") != 4:
        raise ValueError("visual calibration requires four targets per distance bin")
    distance_bins = tuple(tuple(row) for row in visual.get("distance_bins_m", ()))
    if distance_bins != ((3, 6), (6, 10), (10, 14)):
        raise ValueError("visual calibration distance bins must be 3-6/6-10/10-14 m")
    haze_band = tuple(visual.get("main_profile_n5_over_n4_band", ()))
    if haze_band != (0.20, 0.65):
        raise ValueError("haze confirmation band must remain frozen to [0.20, 0.65]")
    if visual.get("clear_minimum_n5_over_n4") != 0.70:
        raise ValueError("clear visual positive-control floor must remain 0.70")
    if visual.get("smoke_maximum_n5_over_n4") != 0.35:
        raise ValueError("smoke stress ceiling must remain 0.35")
    for pattern in ("dispersed", "mixed", "clustered"):
        normalized = normalized_target_generation(design, pattern, 32)
        if pattern == "dispersed" and (
            normalized["cluster_count"],
            normalized["cluster_radius_m"],
            normalized["cluster_fraction"],
        ) != (0, 0.0, 0.0):
            raise ValueError("dispersed target generation must disable clustering")
        if pattern == "mixed" and normalized["cluster_fraction"] not in (0.25, 0.5, 0.75):
            raise ValueError("mixed target generation has an invalid cluster fraction")
        if pattern == "clustered" and normalized["cluster_fraction"] != 1.0:
            raise ValueError("clustered target generation must use cluster_fraction=1")
        if normalized["minimum_obstacle_clearance_m"] != 0.75:
            raise ValueError("frozen generator clearance must match taskgen-4")
        if normalized["minimum_local_occupancy"] != 0.08:
            raise ValueError("frozen occupancy floor must match taskgen-4")

    quality_gates = _mapping(freeze.get("quality_gates"), "quality_gates")
    if set(quality_gates) != set(QUALITY_GATE_FIELDS):
        raise ValueError("quality_gates fields are incomplete or unknown")
    for field in QUALITY_GATE_FIELDS:
        _unit_interval(quality_gates[field], f"quality_gates.{field}")
    if (
        quality_gates["minimum_strong_baseline_n5_over_n2"]
        >= quality_gates["maximum_strong_baseline_n5_over_n2"]
    ):
        raise ValueError("strong-baseline usefulness band must be non-empty")

    methods = _mapping(freeze.get("methods"), "methods")
    arms = _mapping(methods.get("arms"), "method arms")
    if tuple(arms) != REQUIRED_ARMS:
        raise ValueError("method arms must be ordered Q1R1/Q1R0/Q0R1/Q0R0")
    expected_updates = {
        "Q1R1": (True, True),
        "Q1R0": (True, False),
        "Q0R1": (False, True),
        "Q0R0": (False, False),
    }
    for arm, expected in expected_updates.items():
        row = _mapping(arms[arm], f"method arm {arm}")
        actual = (row.get("qd_updates"), row.get("rl_updates"))
        if actual != expected:
            raise ValueError(f"method arm {arm} has incorrect update gates")
        if row.get("fresh_state") is not True:
            raise ValueError(f"method arm {arm} must start from fresh independent state")
    if methods.get("share_trained_state_across_arms") is not False:
        raise ValueError("causal arms cannot share trained state")

    blocks = _sequence(freeze.get("experiment_blocks"), "experiment blocks")
    required_blocks = {
        "native-calibration",
        "n2-load-calibration",
        "training",
        "fleet-scaling",
        "fixed-workload-scaling",
        "single-factor",
        "critical-interactions",
        "validation-screening",
        "baselines",
        "four-arm-causal",
        "online-two-episode",
        "blind-test",
    }
    block_ids = [str(_mapping(row, "experiment block").get("id")) for row in blocks]
    if len(block_ids) != len(set(block_ids)):
        raise ValueError("experiment block IDs must be unique")
    missing_blocks = required_blocks - set(block_ids)
    if missing_blocks:
        raise ValueError(f"freeze is missing experiment blocks: {sorted(missing_blocks)}")

    gates = tuple(freeze.get("required_gates", ()))
    if gates != tuple("ABCDEFGHIJ"):
        raise ValueError("all A-J gates must remain required")
    evidence = set(_sequence(freeze.get("required_episode_evidence"), "episode evidence"))
    for field in ("n0_n5_retained_and_loss_ids", "native_action_receipt", "failure_record"):
        if field not in evidence:
            raise ValueError(f"required episode evidence is missing {field}")
    runtime = _mapping(freeze.get("runtime_policy"), "runtime policy")
    if runtime.get("change_versions_during_window") is not False:
        raise ValueError("version strings must remain frozen during the run window")
    if runtime.get("rerun_blind_test") is not False:
        raise ValueError("blind test reruns must be disabled")
    if runtime.get("continue_after_nonfatal_failure") is not True:
        raise ValueError("nonfatal episode failures must not stop the frozen queue")
    if runtime.get("fatal_validity_failures_pause_queue") is not True:
        raise ValueError("fatal scientific-validity failures must pause the queue")

    return {
        "train_scenarios": len(train),
        "validation_scenarios": len(validation),
        "blind_test_scenarios": test_count,
        "paired_scored_samples_per_condition": test_count * physics_repeats,
        "experiment_blocks": len(block_ids),
    }


def load_and_validate_freeze(path: str | Path) -> tuple[dict[str, Any], dict[str, int]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("experiment freeze must be a JSON object")
    return payload, validate_experiment_freeze(payload)
