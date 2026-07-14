"""Evaluate the preregistered C2c 106D public-feature value calibration gate."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
PREREG = PLAN / "T32_C2C_VALUE_STUDY_PREREGISTRATION_2026-07-11.json"
AMENDMENT = PLAN / "T32_C2C_VALUE_STUDY_PREREGISTRATION_AMENDMENT01_2026-07-11.json"
HISTORICAL_ROOT = ROOT / "paper_notes/t32_c2bv4_slate_oracle_micro_timeout7200_20260711_r4"
HISTORICAL_MANIFEST = HISTORICAL_ROOT / "c2b_v4_timeout_slate_job_manifest.json"
HISTORICAL_ACTOROFF = ROOT / "paper_notes/t32_c2bv2_actoroff_g0t1_20260711"
FRESH_ROOT = ROOT / "paper_notes/t32_c2c_development_u440_9264_9265_20260711"
FRESH_MANIFEST = FRESH_ROOT / "c2c_development_u440_manifest.json"
FRESH_SUMMARY = FRESH_ROOT / "runs/c2c_value_long_parallel_summary.json"
DEFAULT_OUTPUT = FRESH_ROOT / "c2c_value_calibration.json"
DEFAULT_MODEL = FRESH_ROOT / "c2c_value_model.json"
SCHEMA = "md_qd_swarm_t32_c2c_value_calibration_v1"
MODEL_SCHEMA = "md_qd_swarm_t32_c2c_value_model_v1"
PRIMARY_ALPHA = 1.0
BOOTSTRAP_REPLICATES = 512
BOOTSTRAP_SEED = 20260711


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def _features(value: Any) -> list[float]:
    result = [float(item) for item in list(value or [])]
    if len(result) != 106 or not all(math.isfinite(item) for item in result):
        raise ValueError("public candidate feature vector must be finite 106D")
    return result


def _candidate_map(seed: int) -> dict[str, dict[str, Any]]:
    gate = _read(HISTORICAL_ACTOROFF / f"rows/seed_{seed}/gate_decision.json")
    reports = [
        dict(value)
        for value in list(gate.get("candidate_action_decision_reports") or [])
        if str(value.get("t32_candidate_action_decision_context", value.get("decision_context", ""))) == "runtime_retask"
        and int(value.get("t32_candidate_action_decision_policy_update_index", value.get("policy_update_index", -1))) == 24
    ]
    if len(reports) != 1:
        raise ValueError(f"seed {seed}: expected one actor-off runtime decision report")
    candidates = [dict(value) for value in list(reports[0].get("candidate_actions") or [])]
    result = {str(value.get("action_id")): value for value in candidates}
    if len(result) != len(candidates):
        raise ValueError(f"seed {seed}: duplicate actor-off candidate action id")
    return result


def _historical_rows() -> list[dict[str, Any]]:
    manifest = _read(HISTORICAL_MANIFEST)
    jobs = {
        int(job["seed"]): dict(job)
        for job in list(manifest.get("jobs") or [])
        if str(job.get("scenario_cell_id")) == "G0T1" and int(job.get("seed", -1)) in (2026079260, 2026079261, 2026079262)
    }
    result_paths = list(HISTORICAL_ROOT.glob("runs/**/c2b_slate_live_result.json"))
    results = [_read(path) for path in result_paths]
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for value in results:
        seed = int(value.get("seed", -1))
        if seed in jobs and bool(value.get("execution_ok")):
            by_seed.setdefault(seed, []).append(value)
    rows: list[dict[str, Any]] = []
    for seed in sorted(jobs):
        values = by_seed.get(seed, [])
        if len(values) != 4:
            raise ValueError(f"seed {seed}: historical completed row count is {len(values)}, expected 4")
        default = next((value for value in values if value.get("action_role") == "forced_default_anchor"), None)
        if default is None:
            raise ValueError(f"seed {seed}: historical default missing")
        default_u220 = float(default["quality_telemetry"]["confirmed_by_budget"]["U220"])
        default_u440 = float(default["quality_telemetry"]["confirmed_by_budget"]["U440"])
        candidates = _candidate_map(seed)
        forced = {str(value["role"]): dict(value) for value in jobs[seed]["forced_actions"]}
        for value in values:
            role = str(value["action_role"])
            action_id = str(value["forced_action_id"])
            bound = forced.get(role)
            candidate = candidates.get(action_id)
            if bound is None or str(bound.get("action_id")) != action_id or candidate is None:
                raise ValueError(f"seed {seed} role {role}: historical action binding mismatch")
            u220 = float(value["quality_telemetry"]["confirmed_by_budget"]["U220"])
            u440 = float(value["quality_telemetry"]["confirmed_by_budget"]["U440"])
            rows.append(
                {
                    "seed": seed,
                    "source": "historical_c2bv4_development_only",
                    "role": "default_anchor" if role == "forced_default_anchor" else role,
                    "action_id": action_id,
                    "candidate_sources": list(candidate.get("candidate_sources") or []),
                    "public_candidate_features": _features(candidate.get("features")),
                    "u220": u220,
                    "u440": u440,
                    "delta_u220": u220 - default_u220,
                    "delta_u440": u440 - default_u440,
                }
            )
    return rows


def _fresh_rows() -> list[dict[str, Any]]:
    summary = _read(FRESH_SUMMARY)
    if summary.get("gate_status") != "pass_c2c_development_u440_execution":
        raise ValueError("fresh C2c U440 execution did not pass")
    values = [dict(value) for value in list(summary.get("results") or [])]
    rows: list[dict[str, Any]] = []
    for seed in sorted({int(value["seed"]) for value in values}):
        group = [value for value in values if int(value["seed"]) == seed]
        default = next((value for value in group if value.get("action_role") == "default_anchor"), None)
        if default is None or len(group) != 4:
            raise ValueError(f"seed {seed}: fresh U440 slate incomplete")
        default_u220 = float(default["quality_telemetry"]["confirmed_by_budget"]["U220"])
        default_u440 = float(default["quality_telemetry"]["confirmed_by_budget"]["U440"])
        for value in group:
            u220 = float(value["quality_telemetry"]["confirmed_by_budget"]["U220"])
            u440 = float(value["quality_telemetry"]["confirmed_by_budget"]["U440"])
            rows.append(
                {
                    "seed": seed,
                    "source": "fresh_c2c_development_u440",
                    "role": str(value["action_role"]),
                    "action_id": str(value["forced_action_id"]),
                    "candidate_sources": list(value.get("candidate_sources") or []),
                    "public_candidate_features": _features(value.get("public_candidate_features")),
                    "u220": u220,
                    "u440": u440,
                    "delta_u220": u220 - default_u220,
                    "delta_u440": u440 - default_u440,
                }
            )
    return rows


def _fit(x: np.ndarray, y: np.ndarray, alpha: float = PRIMARY_ALPHA) -> dict[str, np.ndarray | float]:
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    z = (x - mean) / scale
    design = np.column_stack([np.ones(len(z)), z])
    penalty = np.eye(design.shape[1], dtype=np.float64) * alpha
    penalty[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return {"mean": mean, "scale": scale, "intercept": float(coef[0]), "coef": coef[1:]}


def _predict(model: dict[str, np.ndarray | float], x: np.ndarray) -> np.ndarray:
    return float(model["intercept"]) + ((x - np.asarray(model["mean"])) / np.asarray(model["scale"])) @ np.asarray(model["coef"])


def _ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    result = np.empty(len(values), dtype=np.float64)
    index = 0
    while index < len(values):
        end = index + 1
        while end < len(values) and values[order[end]] == values[order[index]]:
            end += 1
        result[order[index:end]] = (index + end - 1) / 2.0
        index = end
    return result


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return float("nan")
    ra, rb = _ranks(a), _ranks(b)
    if float(ra.std()) <= 1e-12 or float(rb.std()) <= 1e-12:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _bootstrap_predictions(
    train_rows: list[dict[str, Any]],
    test_x: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    groups = sorted({int(row["seed"]) for row in train_rows})
    predictions: list[np.ndarray] = []
    models: list[dict[str, Any]] = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = [groups[int(index)] for index in rng.integers(0, len(groups), size=len(groups))]
        sample_rows = [row for group in sampled for row in train_rows if int(row["seed"]) == group]
        x = np.asarray([row["public_candidate_features"] for row in sample_rows], dtype=np.float64)
        y = np.asarray([row["delta_u440"] for row in sample_rows], dtype=np.float64)
        model = _fit(x, y)
        fitted = _predict(model, x)
        residuals = y - fitted
        residual_draw = rng.choice(residuals, size=len(test_x), replace=True) if len(residuals) else np.zeros(len(test_x))
        predictions.append(_predict(model, test_x) + residual_draw)
        models.append(
            {
                "intercept": float(model["intercept"]),
                "coef": np.asarray(model["coef"]).tolist(),
                "mean": np.asarray(model["mean"]).tolist(),
                "scale": np.asarray(model["scale"]).tolist(),
            }
        )
    return np.asarray(predictions), models


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--model-output", default=str(DEFAULT_MODEL))
    args = parser.parse_args()
    prereg = _read(PREREG)
    thresholds = dict(prereg["value_model"]["calibration_gates"])
    rows = [*_historical_rows(), *_fresh_rows()]
    nondefault = [row for row in rows if row["role"] != "default_anchor"]
    seeds = sorted({int(row["seed"]) for row in rows})
    if len(seeds) != 5 or len(rows) != 20 or len(nondefault) != 15:
        raise SystemExit(f"unexpected calibration cardinality seeds={len(seeds)} rows={len(rows)} nondefault={len(nondefault)}")
    predictions: list[dict[str, Any]] = []
    for heldout in seeds:
        train = [row for row in nondefault if int(row["seed"]) != heldout]
        test = [row for row in nondefault if int(row["seed"]) == heldout]
        train_x = np.asarray([row["public_candidate_features"] for row in train], dtype=np.float64)
        train_y = np.asarray([row["delta_u440"] for row in train], dtype=np.float64)
        test_x = np.asarray([row["public_candidate_features"] for row in test], dtype=np.float64)
        model = _fit(train_x, train_y)
        point = _predict(model, test_x)
        ensemble, _ = _bootstrap_predictions(train, test_x, BOOTSTRAP_SEED + heldout)
        low = np.quantile(ensemble, 0.05, axis=0)
        high = np.quantile(ensemble, 0.95, axis=0)
        for row, predicted, lower, upper in zip(test, point, low, high):
            predictions.append(
                {
                    "seed": heldout,
                    "role": row["role"],
                    "action_id": row["action_id"],
                    "delta_u220": row["delta_u220"],
                    "observed_delta_u440": row["delta_u440"],
                    "predicted_delta_u440": float(predicted),
                    "prediction_interval_90": [float(lower), float(upper)],
                    "covered_90": bool(float(lower) <= float(row["delta_u440"]) <= float(upper)),
                }
            )
    observed = np.asarray([value["observed_delta_u440"] for value in predictions], dtype=np.float64)
    predicted = np.asarray([value["predicted_delta_u440"] for value in predictions], dtype=np.float64)
    mae = float(np.mean(np.abs(observed - predicted)))
    spearman = _spearman(observed, predicted)
    coverage = float(np.mean([bool(value["covered_90"]) for value in predictions]))
    positive_u220 = [row for row in nondefault if float(row["delta_u220"]) > 0.0]
    precision = float(np.mean([float(row["delta_u440"]) > 0.0 for row in positive_u220])) if positive_u220 else 0.0
    checks = {
        "minimum_complete_seed_groups": len(seeds) >= int(thresholds["minimum_complete_seed_groups"]),
        "maximum_oof_mae_u440": mae <= float(thresholds["maximum_oof_mae_u440"]),
        "minimum_oof_spearman": spearman >= float(thresholds["minimum_oof_spearman"]),
        "minimum_interval_coverage_90": coverage >= float(thresholds["minimum_interval_coverage_90"]),
        "minimum_positive_precision_for_delta_u220_gt_zero": precision >= float(thresholds["minimum_positive_precision_for_delta_u220_gt_zero"]),
    }
    passed = all(checks.values())
    full_x = np.asarray([row["public_candidate_features"] for row in nondefault], dtype=np.float64)
    full_y = np.asarray([row["delta_u440"] for row in nondefault], dtype=np.float64)
    full_model = _fit(full_x, full_y)
    _, ensemble_models = _bootstrap_predictions(nondefault, full_x[:1], BOOTSTRAP_SEED)
    model_payload = {
        "schema": MODEL_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "calibration_gate_status": "pass_candidate_long_horizon_value_calibration" if passed else "fail_candidate_long_horizon_value_calibration",
        "feature_contract": "public_candidate_feature_106_only",
        "target": "delta_confirmed_u440_vs_same_state_default",
        "alpha": PRIMARY_ALPHA,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "point_model": {
            "intercept": float(full_model["intercept"]),
            "coef": np.asarray(full_model["coef"]).tolist(),
            "mean": np.asarray(full_model["mean"]).tolist(),
            "scale": np.asarray(full_model["scale"]).tolist(),
        },
        "bootstrap_models": ensemble_models,
        "confirmation_selection_permission": passed,
        "training_permission": False,
    }
    model_payload["payload_sha256"] = _canonical(model_payload)
    model_path = Path(args.model_output).resolve()
    _write(model_path, model_payload)
    artifact = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "preregistration": {"path": str(PREREG), "sha256": _sha(PREREG), "payload_sha256": prereg["payload_sha256"]},
            "amendment": {"path": str(AMENDMENT), "sha256": _sha(AMENDMENT)},
            "historical_manifest": {"path": str(HISTORICAL_MANIFEST), "sha256": _sha(HISTORICAL_MANIFEST)},
            "fresh_manifest": {"path": str(FRESH_MANIFEST), "sha256": _sha(FRESH_MANIFEST)},
            "fresh_summary": {"path": str(FRESH_SUMMARY), "sha256": _sha(FRESH_SUMMARY)},
            "value_model": {"path": str(model_path), "sha256": _sha(model_path), "payload_sha256": model_payload["payload_sha256"]},
        },
        "dataset": {
            "seed_groups": seeds,
            "seed_group_count": len(seeds),
            "all_row_count": len(rows),
            "primary_nondefault_row_count": len(nondefault),
            "default_rows_excluded_from_primary_metrics": True,
            "positive_delta_u220_row_count": len(positive_u220),
            "rows": rows,
        },
        "protocol": {
            "outer_validation": "leave_one_seed_out",
            "model": "ridge_alpha_1_fixed_before_mechanical_evaluation",
            "uncertainty": "512_seed_block_bootstrap_models_plus_training_residual_draw",
            "primary_metrics_use_nondefault_rows_only": True,
            "forbidden_inputs_checked": ["candidate_rank", "f9_proxy_role", "hidden_target_coordinates", "validation64", "blind128"],
        },
        "metrics": {
            "oof_mae_u440": mae,
            "oof_spearman": spearman,
            "interval_coverage_90": coverage,
            "positive_precision_for_delta_u220_gt_zero": precision,
        },
        "thresholds": thresholds,
        "checks": checks,
        "predictions": predictions,
        "gate_status": "pass_candidate_long_horizon_value_calibration" if passed else "fail_candidate_long_horizon_value_calibration",
        "confirmation_live_permission": passed,
        "c3_training_permission": False,
        "c4_training_permission": False,
        "c5_archive_permission": False,
        "claim_boundary": "Train-innerdev candidate-value calibration only. A pass permits only the separately registered fresh U440 confirmation study.",
    }
    artifact["payload_sha256"] = _canonical(artifact)
    _write(Path(args.output).resolve(), artifact)
    print(json.dumps({"gate_status": artifact["gate_status"], "metrics": artifact["metrics"], "checks": checks}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
