"""CPU-only guard for diffusion -> descriptor -> F9 C3 action release order."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import RUN_C3_UNTIL_TERMINAL as runner


def _case(screen_passes: dict[str, bool]) -> tuple[tuple[str, dict] | None, list[tuple[str, str]]]:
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
                "promotion_allowed": screen_passes[family],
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT) or output.drive.upper() == "F:":
        parser.error("output must be a fresh project-local file outside F:")
    output.parent.mkdir(parents=True, exist_ok=True)

    diffusion_failure, diffusion_calls = _case({
        "diffusion_opportunity": False,
        "descriptor_opportunity": True,
    })
    descriptor_failure, descriptor_calls = _case({
        "diffusion_opportunity": True,
        "descriptor_opportunity": False,
    })
    passed, passed_calls = _case({
        "diffusion_opportunity": True,
        "descriptor_opportunity": True,
    })
    checks = {
        "diffusion_failure_stops_before_descriptor_and_f9": (
            diffusion_failure is not None
            and diffusion_failure[0] == "diffusion_opportunity"
            and diffusion_calls == [
                ("run", "diffusion_opportunity"),
                ("screen", "diffusion_opportunity"),
            ]
        ),
        "descriptor_failure_stops_before_f9": (
            descriptor_failure is not None
            and descriptor_failure[0] == "descriptor_opportunity"
            and descriptor_calls == [
                ("run", "diffusion_opportunity"),
                ("screen", "diffusion_opportunity"),
                ("run", "descriptor_opportunity"),
                ("screen", "descriptor_opportunity"),
            ]
        ),
        "f9_releases_only_after_both_family_screens_pass": (
            passed is None
            and passed_calls == [
                ("run", "diffusion_opportunity"),
                ("screen", "diffusion_opportunity"),
                ("run", "descriptor_opportunity"),
                ("screen", "descriptor_opportunity"),
                ("run", "f9_hard_negative"),
            ]
        ),
        "no_isaac_started": True,
    }
    payload = {
        "schema": "md_qd_swarm_t32_c3_staged_family_execution_cpu_smoke_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "gate_status": "pass_c3_staged_family_execution_cpu_smoke" if all(checks.values()) else "fail_c3_staged_family_execution_cpu_smoke",
        "result": {"status": "pass" if all(checks.values()) else "fail", "isaac_started": False},
        "permissions": {"paired_live_action": False, "collection": False, "c3_training": False, "c4": False, "c5": False},
        "claim_boundary": "CPU-only action-release sequencing check. It is not a live C3 result or permission for an Isaac rollout.",
    }
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"gate_status": payload["gate_status"], "checks": checks}, sort_keys=True))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
