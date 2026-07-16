"""CPU-only guard for negative-label admission across the C3 action slate."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import RUN_C3_UNTIL_TERMINAL as runner  # noqa: E402


def _case(screens: dict[str, dict[str, bool]]) -> tuple[tuple[str, dict] | None, list[tuple[str, str]]]:
    calls: list[tuple[str, str]] = []
    original_run = runner._run_forced_role
    original_screen = runner._family_screen
    try:
        def fake_run(*_args, role: str, **_kwargs) -> None:
            calls.append(("run", role))

        def fake_screen(*args, **_kwargs) -> dict:
            family = str(args[-1])
            calls.append(("screen", family))
            return {
                "screen_family": family,
                "families": [family],
                **screens[family],
            }

        runner._run_forced_role = fake_run
        runner._family_screen = fake_screen
        result = runner._run_staged_action_families(
            ROOT,
            {"paired_cohort_id": "cpu-smoke"},
            [],
            [],
            "G0T1",
        )
        return result, calls
    finally:
        runner._run_forced_role = original_run
        runner._family_screen = original_screen


def _complete_pair_case(*, g0_promotion: bool, g1_promotion: bool) -> tuple[int, list[tuple[str, str]]]:
    """Run the terminal control flow with no Isaac process or file mutation."""

    calls: list[tuple[str, str]] = []
    names = (
        "_check_no_old_runtime",
        "_latest_bundle",
        "_require_current_bundle",
        "_bundle_jobs",
        "_discover_or_replay",
        "_audit",
        "_terminal_record",
    )
    original = {name: getattr(runner, name) for name in names}
    try:
        runner._check_no_old_runtime = lambda _root: calls.append(("runtime", "check"))
        runner._latest_bundle = lambda root: root / "cpu_only_bundle.json"
        runner._require_current_bundle = lambda _path: {"paired_cohort_id": "cpu_only"}
        runner._bundle_jobs = lambda _bundle, cell: [cell]
        runner._discover_or_replay = lambda _root, _bundle, _jobs, cell: (
            calls.append(("discover", cell)) or None
        )

        def fake_audit(_root, _bundle, jobs, cell):
            calls.append(("audit", cell))
            return {
                "fresh_train_collection_release": True,
                "label_collection_allowed": True,
                "promotion_allowed": g0_promotion if cell == "G0T1" else g1_promotion,
                "gate_status": "valid_negative_cpu_case",
            }

        runner._audit = fake_audit
        runner._terminal_record = lambda *_args, **_kwargs: (
            calls.append(("terminal", str(_kwargs.get("outcome") or "")))
            or ROOT / "cpu_only_terminal.json"
        )
        return runner.execute(ROOT), calls
    finally:
        for name, value in original.items():
            setattr(runner, name, value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT) or output.drive.upper() == "F:":
        parser.error("output must be a fresh project-local file outside F:")
    output.parent.mkdir(parents=True, exist_ok=True)

    valid_loss, valid_loss_calls = _case({
        "diffusion_opportunity": {"promotion_allowed": False, "label_collection_allowed": True},
        "descriptor_opportunity": {"promotion_allowed": False, "label_collection_allowed": True},
    })
    invalid_diffusion, invalid_diffusion_calls = _case({
        "diffusion_opportunity": {"promotion_allowed": False, "label_collection_allowed": False},
        "descriptor_opportunity": {"promotion_allowed": True, "label_collection_allowed": True},
    })
    invalid_descriptor, invalid_descriptor_calls = _case({
        "diffusion_opportunity": {"promotion_allowed": False, "label_collection_allowed": True},
        "descriptor_opportunity": {"promotion_allowed": False, "label_collection_allowed": False},
    })
    all_positive, all_positive_calls = _case({
        "diffusion_opportunity": {"promotion_allowed": True, "label_collection_allowed": True},
        "descriptor_opportunity": {"promotion_allowed": True, "label_collection_allowed": True},
    })
    all_negative_terminal, all_negative_terminal_calls = _complete_pair_case(
        g0_promotion=False,
        g1_promotion=False,
    )
    full_calls = [
        ("run", "diffusion_opportunity"),
        ("screen", "diffusion_opportunity"),
        ("run", "descriptor_opportunity"),
        ("screen", "descriptor_opportunity"),
        ("run", "f9_hard_negative"),
    ]
    checks = {
        "valid_scientific_losses_continue_through_descriptor_and_f9": (
            valid_loss is None and valid_loss_calls == full_calls
        ),
        "invalid_diffusion_label_stops_before_descriptor_and_f9": (
            invalid_diffusion is not None
            and invalid_diffusion[0] == "diffusion_opportunity"
            and invalid_diffusion_calls == [
                ("run", "diffusion_opportunity"),
                ("screen", "diffusion_opportunity"),
            ]
        ),
        "invalid_descriptor_label_stops_before_f9": (
            invalid_descriptor is not None
            and invalid_descriptor[0] == "descriptor_opportunity"
            and invalid_descriptor_calls == full_calls[:-1]
        ),
        "positive_families_still_execute_complete_slate": (
            all_positive is None and all_positive_calls == full_calls
        ),
        "complete_negative_g0_and_g1_do_not_censor_fresh_train_collection_release": (
            all_negative_terminal == runner.EXIT_SOURCE_GAP
            and all_negative_terminal_calls
            == [
                ("runtime", "check"),
                ("discover", "G0T1"),
                ("audit", "G0T1"),
                ("discover", "G1T1"),
                ("audit", "G1T1"),
                ("terminal", "current_source_gap_after_execution_valid_pairs"),
            ]
        ),
        "no_isaac_started": True,
    }
    payload = {
        "schema": "md_qd_swarm_t32_c3_staged_family_execution_cpu_smoke_v3",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "gate_status": "pass_c3_staged_family_execution_cpu_smoke" if all(checks.values()) else "fail_c3_staged_family_execution_cpu_smoke",
        "result": {"status": "pass" if all(checks.values()) else "fail", "isaac_started": False},
        "permissions": {"paired_live_action": False, "collection": False, "c3_training": False, "c4": False, "c5": False},
        "claim_boundary": "CPU-only negative-label admission sequencing check; no Isaac rollout or C3 performance claim.",
    }
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"gate_status": payload["gate_status"], "checks": checks}, sort_keys=True))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
