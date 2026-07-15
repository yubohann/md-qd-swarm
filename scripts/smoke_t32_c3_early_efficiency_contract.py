"""CPU-only smoke for the City-Lite C3 U220 early-efficiency contract."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import audit_t32_city_lite_c3_paired_cohort as auditor
from method.t32_qd_rl.closed_loop_labels import C3_RETURN_WEIGHTS, score_closed_loop_return
import run_t32_c3_forced_return_label as forced


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _row(seed: int, role: str, *, auc: float, u500: float, delta: float | None = None) -> dict:
    row = {
        "base_seed": seed,
        "role": role,
        "confirmed_u500": u500,
        "aurc_confirmed_u220": auc,
        "c3_return_delta_vs_default": 0.02 * (0.0 if delta is None else delta),
        "execution_valid": True,
        "hidden_leakage": False,
    }
    if delta is not None:
        row["delta_aurc_confirmed_u220"] = delta
    return row


def _envelope(dispatch: Path, seeds: list[int], *, terminal_regression: bool = False) -> dict:
    rows: list[dict] = []
    for seed in seeds:
        rows.append(_row(seed, "heuristic_default", auc=100.0, u500=32.0))
        rows.append(_row(seed, "diffusion_opportunity", auc=104.0, u500=31.0 if terminal_regression and seed == seeds[0] else 32.0, delta=4.0))
        rows.append(_row(seed, "descriptor_opportunity", auc=103.0, u500=32.0, delta=3.0))
        rows.append(_row(seed, "f9_hard_negative", auc=90.0, u500=30.0))
    return {
        "schema": auditor.SCHEMA,
        "cohort_id": "city_lite_smoke_early_efficiency_cohort_v1",
        "expected_seeds": seeds,
        "families": list(auditor.FAMILIES),
        "primary_delta_metric": auditor.PRIMARY_DELTA_METRIC,
        "primary_horizon_updates": auditor.PRIMARY_HORIZON_UPDATES,
        "dispatch": {"path": str(dispatch), "sha256": auditor._sha256(dispatch)},
        "rows": rows,
    }


def _family_screen_envelope(dispatch: Path, seeds: list[int], *, terminal_regression: bool = False) -> dict:
    rows: list[dict] = []
    for seed in seeds:
        rows.append(_row(seed, "heuristic_default", auc=100.0, u500=32.0))
        rows.append(_row(
            seed,
            "diffusion_opportunity",
            auc=104.0,
            u500=31.0 if terminal_regression and seed == seeds[0] else 32.0,
            delta=4.0,
        ))
    return {
        "schema": auditor.FAMILY_SCREEN_SCHEMA,
        "cohort_id": "city_lite_smoke_early_efficiency_cohort_v1",
        "expected_seeds": seeds,
        "families": ["diffusion_opportunity"],
        "screen_family": "diffusion_opportunity",
        "primary_delta_metric": auditor.PRIMARY_DELTA_METRIC,
        "primary_horizon_updates": auditor.PRIMARY_HORIZON_UPDATES,
        "dispatch": {"path": str(dispatch), "sha256": auditor._sha256(dispatch)},
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT) or output.drive.upper() == "F:":
        parser.error("output must be a fresh project-local file outside F:")
    gate = {
        "target_state_events": [
            {"event": "target_confirmed_release_agents", "target_index": 1, "policy_update_index": 0},
            {"event": "target_confirmed_release_agents", "target_index": 2, "policy_update_index": 10},
            {"event": "target_confirmed_release_agents", "target_index": 3, "policy_update_index": 120},
            {"event": "target_confirmed_release_agents", "target_index": 4, "policy_update_index": 221},
        ]
    }
    with tempfile.TemporaryDirectory(prefix="c3-early-efficiency-smoke-", dir=ROOT / "debug") as temporary:
        work = Path(temporary)
        dispatch = work / "dispatch.json"
        _write(
            dispatch,
            {
                "schema": auditor.DISPATCH_SCHEMA,
                "scene_id": auditor.SCENE_ID,
                "return_contract": {
                    "name": auditor.RETURN_CONTRACT,
                    "weights": asdict(C3_RETURN_WEIGHTS),
                    "primary_metric": "auc_confirmed_u220",
                    "primary_horizon_updates": 220,
                    "terminal_u500_policy": "hard_non_regression_only",
                },
            },
        )
        seeds = list(range(610000001, 610000001 + auditor.MIN_COHORT_SIZE))
        good_input, good_output = work / "good.json", work / "good_audit.json"
        _write(good_input, _envelope(dispatch, seeds))
        good = auditor.audit(good_input, good_output)
        bad_input, bad_output = work / "bad.json", work / "bad_audit.json"
        _write(bad_input, _envelope(dispatch, seeds, terminal_regression=True))
        bad = auditor.audit(bad_input, bad_output)
        screen_input, screen_output = work / "diffusion_screen.json", work / "diffusion_screen_audit.json"
        _write(screen_input, _family_screen_envelope(dispatch, seeds))
        screen = auditor.audit(screen_input, screen_output, screen_family="diffusion_opportunity")
        screen_bad_input, screen_bad_output = work / "diffusion_screen_bad.json", work / "diffusion_screen_bad_audit.json"
        _write(screen_bad_input, _family_screen_envelope(dispatch, seeds, terminal_regression=True))
        screen_bad = auditor.audit(screen_bad_input, screen_bad_output, screen_family="diffusion_opportunity")
        early_score = score_closed_loop_return(
            delta_confirmed_by_budget={"U120": 0.0, "U220": 0.0, "U440": 0.0, "U500": 5.0},
            delta_aurc_confirmed=0.0,
            delta_qd_score=0.0,
            duplicate_coverage_delta=0.0,
            missed_target_delta=0.0,
            route_executed=True,
            safety_fail=False,
            hidden_leakage=False,
            weights=C3_RETURN_WEIGHTS,
            delta_aurc_confirmed_u220=10.0,
        )
        checks = {
            "u220_auc_uses_unique_confirmation_events_and_fixed_horizon": forced._confirmed_auc(gate, horizon_update=220) == 530.0,
            "new_c3_return_ignores_terminal_u500_for_ranking": early_score == 0.2,
            "early_efficiency_cohort_passes_with_u500_nonregression": good.get("promotion_allowed") is True,
            "terminal_u500_regression_fails_even_with_positive_u220_auc": bad.get("promotion_allowed") is False
            and any(not row["terminal_u500_non_regression"] for row in bad["individual_losses"]),
            "diffusion_family_screen_passes_before_descriptor_or_f9_exists": (
                screen.get("promotion_allowed") is True
                and screen.get("families") == ["diffusion_opportunity"]
                and screen.get("gate_status") == "pass_city_lite_diffusion_opportunity_family_screen"
            ),
            "diffusion_family_screen_keeps_terminal_non_regression_hard": (
                screen_bad.get("promotion_allowed") is False
                and any(not row["terminal_u500_non_regression"] for row in screen_bad["individual_losses"])
            ),
            "bootstrap_summary_emitted": all(
                result["paired_bootstrap"]["resamples"] == 4096
                for result in good["family_results"].values()
            ),
            "no_isaac_started": True,
        }
    payload = {
        "schema": "md_qd_swarm_t32_c3_early_efficiency_cpu_smoke_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "gate_status": "pass_c3_early_efficiency_cpu_smoke" if all(checks.values()) else "fail_c3_early_efficiency_cpu_smoke",
        "result": {"status": "pass" if all(checks.values()) else "fail", "isaac_started": False},
        "permissions": {"paired_live_action": False, "collection": False, "c3_training": False, "c4": False, "c5": False},
        "claim_boundary": "CPU-only metric, terminal-non-regression, and cohort-audit validation. It is not Isaac runtime evidence or a C3 result.",
    }
    _write(output, payload)
    print(json.dumps({"gate_status": payload["gate_status"], "checks": checks}, sort_keys=True))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
