"""Legacy E9 live cf2x diagnostic matrix runner.

This historical runner predates the current scenario G x T and method Q x R
factorial protocol.  Its method list mixes proposed variants, diagnostics,
negative controls and an oracle, so its rows cannot be current formal evidence.
Execution requires an explicit legacy-diagnostic opt-in and can never grant
paper-table permission.  A new JobManifest-bound formal runner is required.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ISAACLAB_ROOT = ROOT.parents[2]
ISAACLAB_BAT = ISAACLAB_ROOT / "isaaclab.bat"
LIVE_RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
RUNNER_AUTHORITY_SCOPE = "legacy_diagnostic_only"
CURRENT_FORMAL_EVIDENCE_ALLOWED = False
DEFAULT_E8G_LIVE_GATE = (
    ROOT
    / "paper_notes"
    / "s4_s5_e8g_online_rollout_qdac_mappo_smoke3_20260701"
    / "live_retest_checkpoint_gate.json"
)
DEFAULT_E8J_GATE = ROOT / "paper_notes" / "s4_s5_e8_city_full_raycast_aggregation_20260629" / "gate_decision.json"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "s4_s5_e9_live_cf2x_formal_matrix_20260629"
DEFAULT_CITY_MANIFEST_DIR = ROOT / "isaaclab_high_fidelity_scenes" / "hi_fi_search_rescue_rivermark_city"
DEFAULT_PUBLIC_MANIFEST = DEFAULT_CITY_MANIFEST_DIR / "hi_fi_search_rescue_rivermark_city_public_mission_manifest.json"
DEFAULT_HIDDEN_MANIFEST = DEFAULT_CITY_MANIFEST_DIR / "hi_fi_search_rescue_rivermark_city_evaluator_hidden_targets.json"

METHODS = [
    "proposed_descriptor_conditioned_qd_rl",
    "proposed_no_desc",
    "proposed_shuffled_desc",
    "racer_fuel_coverage_baseline",
    "frontier_utility_baseline",
    "nearest_frontier_baseline",
    "random_frontier_same_sensor_budget",
    "hover_no_search",
    "oracle_target_coordinate_upper_bound",
]
DEFAULT_SEEDS = [2026062900 + index for index in range(10)]
DEFAULT_REPEATS = [0, 1, 2]
CANONICAL_EXPECTED_FULL_ROW_COUNT = len(METHODS) * len(DEFAULT_SEEDS) * len(DEFAULT_REPEATS)

ORACLE_METHOD = "oracle_target_coordinate_upper_bound"
HOVER_METHOD = "hover_no_search"
SEARCH_DIVERSITY_METHODS = {method for method in METHODS if method != HOVER_METHOD}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _command_arg(command: list[str], name: str) -> str | None:
    expanded: list[str] = []
    for value in command:
        text = str(value)
        if text.startswith("@"):
            argfile = Path(text[1:])
            if argfile.is_file():
                expanded.extend(
                    line.strip()
                    for line in argfile.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                )
                continue
        expanded.append(text)
    for index, value in enumerate(expanded[:-1]):
        if str(value) == str(name):
            return str(expanded[index + 1])
    return None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_matrix_status(output_dir: Path, payload: dict[str, Any]) -> None:
    """Write a lightweight run sentinel for external monitors/operators."""

    path = output_dir / "matrix_run_status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    status_text = json.dumps(payload, indent=2, sort_keys=True)
    for attempt in range(5):
        try:
            tmp_path.write_text(status_text, encoding="utf-8")
            tmp_path.replace(path)
            return
        except PermissionError as exc:
            if attempt == 4:
                fallback = path.with_name(f"{path.stem}_write_error.json")
                fallback.write_text(
                    json.dumps(
                        {
                            "schema": "s4_s5_e9_matrix_run_status_write_error_v1",
                            "error": repr(exc),
                            "payload": payload,
                        },
                        indent=2,
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )
                return
            time.sleep(0.25 * float(attempt + 1))


def _kill_process_tree(process: subprocess.Popen[Any], stream: Any, *, reason: str) -> None:
    """Best-effort cleanup for Windows cmd.exe -> isaaclab.bat -> python/kit trees."""

    if process.poll() is not None:
        return
    stream.write(f"\nE9 row cleanup requested: {reason}; pid={process.pid}\n")
    stream.flush()
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    else:
        process.kill()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        stream.write(f"\nE9 row cleanup still waiting after taskkill/kill; pid={process.pid}\n")
        stream.flush()
        try:
            process.kill()
        except OSError:
            pass


def _run_row_command_with_tree_timeout(
    command: list[str],
    *,
    cwd: Path,
    stream: Any,
    timeout_sec: int,
) -> int:
    """Run one Isaac row and kill the full process tree on timeout."""

    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        stdout=stream,
        stderr=subprocess.STDOUT,
        text=True,
        creationflags=creationflags,
    )
    try:
        return int(process.wait(timeout=int(timeout_sec)))
    except subprocess.TimeoutExpired:
        stream.write(f"\nE9 row timed out after {int(timeout_sec)} seconds.\n")
        _kill_process_tree(process, stream, reason="row_timeout")
        return -9
    except KeyboardInterrupt:
        _kill_process_tree(process, stream, reason="keyboard_interrupt")
        raise


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _finite_mean(values: list[float]) -> float | None:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return None
    return float(sum(finite) / len(finite))


def _descriptor_mse(left: Any, right: Any) -> float | None:
    if not isinstance(left, list) or not isinstance(right, list):
        return None
    pairs: list[tuple[float, float]] = []
    for a, b in zip(left, right):
        try:
            af = float(a)
            bf = float(b)
        except (TypeError, ValueError):
            continue
        if math.isfinite(af) and math.isfinite(bf):
            pairs.append((af, bf))
    if not pairs:
        return None
    return float(sum((a - b) ** 2 for a, b in pairs) / len(pairs))


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--allow-legacy-diagnostic-runner",
        action="store_true",
        help=(
            "Required explicit opt-in for historical diagnostic reproduction. "
            "This never enables current formal evidence or paper-table permission."
        ),
    )
    parser.add_argument("--public-manifest", default=str(DEFAULT_PUBLIC_MANIFEST))
    parser.add_argument("--hidden-manifest", default=str(DEFAULT_HIDDEN_MANIFEST))
    parser.add_argument(
        "--target-manifest-root",
        default="",
        help=(
            "Optional E10 target-density manifest root. When set with --target-count, "
            "each row resolves T{count}_seed{seed}/target_density_T{count}_seed{seed}_*.json "
            "instead of reusing one fixed manifest."
        ),
    )
    parser.add_argument(
        "--target-count",
        type=int,
        default=0,
        help="Optional target count for --target-manifest-root, e.g. 4, 8, or 16.",
    )
    parser.add_argument(
        "--allow-legacy-high-density-target-manifests",
        action="store_true",
        help=(
            "Diagnostic escape hatch only. By default T32+ target-density manifests must use "
            "local_drivable_surface ground mode and the placement audit filter."
        ),
    )
    parser.add_argument("--e8g-gate", default=str(DEFAULT_E8G_LIVE_GATE))
    parser.add_argument("--e8j-gate", default=str(DEFAULT_E8J_GATE))
    parser.add_argument("--schema-name", default="md_qd_swarm_s4_s5_e9_legacy_diagnostic_matrix_v2")
    parser.add_argument("--change-id", default="s4_s5_e9_live_cf2x_formal_matrix_20260629")
    parser.add_argument("--matrix-scope", default=RUNNER_AUTHORITY_SCOPE)
    parser.add_argument(
        "--claim-boundary-label",
        default=(
            "Legacy E9 rows are diagnostic history only and are incompatible with "
            "the current factorial formal protocol."
        ),
    )
    parser.add_argument("--seeds", nargs="*", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--repeats", nargs="*", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--methods", nargs="*", choices=METHODS, default=METHODS)
    parser.add_argument("--coverage-seed-phases", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--coverage-seed-phase-cap-cells", type=int, default=1)
    parser.add_argument(
        "--enable-descriptor-utility-route-bias",
        action="store_true",
        help=(
            "Enable an experimental proposed-only public frontier utility route bias. "
            "It is off by default because the 20260629 pilot improved first detection "
            "but lost 4/4 confirmation."
        ),
    )
    parser.add_argument(
        "--enable-post-confirm-sentinel-reassignment",
        action="store_true",
        help="Enable proposed-family target-free public frontier continuation after target confirmation.",
    )
    parser.add_argument(
        "--post-confirm-sentinel-mode",
        choices=["north_high", "balanced", "descriptor_workload", "coverage_retention_local"],
        default="north_high",
    )
    parser.add_argument("--post-confirm-sentinel-hold-updates", type=int, default=36)
    parser.add_argument("--post-confirm-sentinel-coverage-retention-max-distance-m", type=float, default=18.0)
    parser.add_argument("--post-confirm-sentinel-coverage-retention-min-info-gain", type=float, default=2.0)
    parser.add_argument("--post-confirm-sentinel-coverage-retention-sector-weight", type=float, default=2.25)
    parser.add_argument("--enable-post-confirm-sentinel-coverage-retention-fallback", action="store_true")
    parser.add_argument("--enable-post-confirm-sentinel-semantic-authority-gate", action="store_true")
    parser.add_argument("--post-confirm-sentinel-semantic-min-spread", type=float, default=0.75)
    parser.add_argument("--post-confirm-sentinel-semantic-min-coverage", type=float, default=0.75)
    parser.add_argument("--post-confirm-sentinel-semantic-max-revisit", type=float, default=0.35)
    parser.add_argument("--post-confirm-sentinel-semantic-min-scout", type=float, default=0.70)
    parser.add_argument("--post-confirm-sentinel-semantic-max-neutral-regret", type=float, default=1.10)
    parser.add_argument("--post-confirm-sentinel-semantic-max-overrides", type=int, default=-1)
    parser.add_argument("--enable-post-confirm-sentinel-route-tail-reservation", action="store_true")
    parser.add_argument(
        "--enable-descriptor-sector-route-balance",
        action="store_true",
        help="Enable proposed-only target-free public volume sector-balanced initial routes.",
    )
    parser.add_argument(
        "--enable-proposed-neutral-public-sweep-base",
        action="store_true",
        help=(
            "For proposed rows, preserve the neutral public sweep initial route "
            "floor while keeping descriptor-conditioned dynamic reseed weights."
        ),
    )
    parser.add_argument(
        "--enable-actor-frontier-route-starts",
        action="store_true",
        help="Enable proposed-only target-free public route starts from the trained actor frontier head.",
    )
    parser.add_argument(
        "--enable-route-level-teacher",
        action="store_true",
        help="Enable proposed-only route-level public-cell teacher artifact replay.",
    )
    parser.add_argument("--route-level-teacher-artifact", default="")
    parser.add_argument(
        "--enable-dynamic-public-route-reseed",
        action="store_true",
        help="Enable proposed-only target-free dynamic public frontier reseeding.",
    )
    parser.add_argument("--enable-dynamic-reseed-for-descriptor-ablations", action="store_true")
    parser.add_argument("--dynamic-route-reseed-period-updates", type=int, default=12)
    parser.add_argument("--dynamic-route-reseed-min-age-updates", type=int, default=6)
    parser.add_argument("--dynamic-route-reseed-max-agents", type=int, default=2)
    parser.add_argument("--dynamic-route-reseed-persistent-agent-floor", type=int, default=0)
    parser.add_argument(
        "--dynamic-route-reseed-persistent-agent-selection",
        choices=["source", "segment_spread", "spatial_spread"],
        default="source",
    )
    parser.add_argument("--enable-public-route-prefix-continuity-protection", action="store_true")
    parser.add_argument("--public-route-prefix-continuity-max-tail-cells", type=int, default=2)
    parser.add_argument("--enable-public-schedule-local-continuity-lookahead", action="store_true")
    parser.add_argument("--public-schedule-local-continuity-lookahead-cells", type=int, default=4)
    parser.add_argument("--public-schedule-local-continuity-min-cost-ratio", type=float, default=1.50)
    parser.add_argument("--enable-descriptor-workload-segment-retasking", action="store_true")
    parser.add_argument("--dynamic-route-reseed-no-discovery-updates", type=int, default=10)
    parser.add_argument("--dynamic-route-reseed-min-info-gain", type=float, default=2.0)
    parser.add_argument("--dynamic-route-descriptor-residual-scale", type=float, default=1.0)
    parser.add_argument("--enable-dynamic-route-frontier-debt", action="store_true")
    parser.add_argument("--dynamic-route-frontier-debt-weight", type=float, default=8.0)
    parser.add_argument("--dynamic-route-frontier-debt-xy-bins", type=int, default=4)
    parser.add_argument("--enable-dynamic-route-coverage-retention-telemetry", action="store_true")
    parser.add_argument("--enable-dynamic-route-coverage-retention-authority", action="store_true")
    parser.add_argument("--enable-dynamic-route-coverage-retention-tail-queue", action="store_true")
    parser.add_argument("--dynamic-route-coverage-retention-min-priority", type=float, default=0.75)
    parser.add_argument("--dynamic-route-coverage-retention-max-neutral-regret", type=float, default=0.0)
    parser.add_argument("--dynamic-route-coverage-retention-tail-queue-max-neutral-regret", type=float, default=0.0)
    parser.add_argument("--dynamic-route-coverage-retention-tail-queue-max-route-length-m", type=float, default=0.0)
    parser.add_argument("--dynamic-route-coverage-retention-min-update", type=int, default=48)
    parser.add_argument("--dynamic-route-coverage-retention-min-no-discovery-updates", type=int, default=0)
    parser.add_argument("--dynamic-route-coverage-retention-distance-cost", type=float, default=0.08)
    parser.add_argument("--dynamic-route-coverage-retention-sector-weight", type=float, default=1.0)
    parser.add_argument("--enable-dynamic-route-semantic-volume-debt", action="store_true")
    parser.add_argument("--dynamic-route-semantic-volume-debt-weight", type=float, default=4.0)
    parser.add_argument("--dynamic-route-semantic-volume-debt-xy-bins", type=int, default=4)
    parser.add_argument("--dynamic-route-semantic-volume-debt-z-bins", type=int, default=3)
    parser.add_argument("--dynamic-route-semantic-volume-min-spread", type=float, default=0.75)
    parser.add_argument("--dynamic-route-semantic-volume-min-coverage", type=float, default=0.75)
    parser.add_argument("--dynamic-route-semantic-volume-max-revisit", type=float, default=0.35)
    parser.add_argument("--dynamic-route-semantic-volume-min-scout", type=float, default=0.70)
    parser.add_argument("--dynamic-route-semantic-volume-revisit-window-updates", type=int, default=48)
    parser.add_argument("--dynamic-route-semantic-volume-revisit-penalty", type=float, default=0.75)
    parser.add_argument("--dynamic-route-semantic-volume-cumulative-revisit-weight", type=float, default=0.0)
    parser.add_argument("--dynamic-route-semantic-volume-east-high-bonus-weight", type=float, default=0.0)
    parser.add_argument("--dynamic-route-semantic-volume-east-high-max-neutral-regret", type=float, default=0.0)
    parser.add_argument("--dynamic-route-semantic-descriptor-public-info-max-neutral-regret", type=float, default=0.0)
    parser.add_argument("--enable-dynamic-route-semantic-east-high-info-gain-guard", action="store_true")
    parser.add_argument("--enable-dynamic-route-semantic-east-high-tail-queue", action="store_true")
    parser.add_argument("--dynamic-route-semantic-east-high-tail-queue-min-update", type=int, default=48)
    parser.add_argument("--dynamic-route-semantic-east-high-tail-queue-min-priority", type=float, default=0.75)
    parser.add_argument("--dynamic-route-semantic-east-high-tail-queue-max-per-row", type=int, default=1)
    parser.add_argument("--dynamic-route-semantic-east-high-tail-queue-max-route-length-m", type=float, default=0.0)
    parser.add_argument("--enable-dynamic-route-semantic-east-high-local-cluster", action="store_true")
    parser.add_argument("--dynamic-route-semantic-east-high-local-cluster-size", type=int, default=0)
    parser.add_argument("--dynamic-route-semantic-east-high-local-cluster-radius-m", type=float, default=16.0)
    parser.add_argument("--dynamic-route-semantic-east-high-local-cluster-max-per-row", type=int, default=0)
    parser.add_argument(
        "--enable-dynamic-route-semantic-east-high-local-cluster-source-tail",
        action="store_true",
    )
    parser.add_argument(
        "--enable-dynamic-route-semantic-east-high-suppressed-source-prefix",
        action="store_true",
    )
    parser.add_argument(
        "--dynamic-route-semantic-east-high-suppressed-source-prefix-max-cells",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--dynamic-route-semantic-east-high-suppressed-source-prefix-max-route-length-m",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--dynamic-route-semantic-east-high-tail-queue-distance-timeout-max-updates",
        type=int,
        default=0,
    )
    parser.add_argument("--enable-post-confirm-preserve-semantic-east-high-tail-queue", action="store_true")
    parser.add_argument("--enable-post-confirm-preserve-active-semantic-east-high-goal", action="store_true")
    parser.add_argument("--post-confirm-preserve-active-semantic-east-high-goal-max-count", type=int, default=1)
    parser.add_argument("--dynamic-route-semantic-volume-low-altitude-bonus-weight", type=float, default=0.0)
    parser.add_argument("--dynamic-route-semantic-volume-low-altitude-max-neutral-regret", type=float, default=0.0)
    parser.add_argument("--enable-dynamic-route-high-over-low-revisit-telemetry", action="store_true")
    parser.add_argument("--dynamic-route-high-over-low-revisit-overflight-xy-radius-m", type=float, default=3.0)
    parser.add_argument("--dynamic-route-high-over-low-revisit-min-z-gap-m", type=float, default=4.0)
    parser.add_argument("--dynamic-route-high-over-low-revisit-standoff-min-xy-m", type=float, default=4.0)
    parser.add_argument("--dynamic-route-high-over-low-revisit-standoff-max-xy-m", type=float, default=14.0)
    parser.add_argument("--dynamic-route-high-over-low-revisit-standoff-max-z-gap-m", type=float, default=3.0)
    parser.add_argument("--enable-dynamic-route-high-over-low-revisit-authority", action="store_true")
    parser.add_argument("--dynamic-route-high-over-low-revisit-authority-min-priority", type=float, default=0.60)
    parser.add_argument("--dynamic-route-high-over-low-revisit-authority-max-neutral-regret", type=float, default=2.0)
    parser.add_argument("--dynamic-route-high-over-low-revisit-authority-min-update", type=int, default=48)
    parser.add_argument("--dynamic-route-high-over-low-revisit-authority-min-age-updates", type=int, default=0)
    parser.add_argument("--dynamic-route-high-over-low-revisit-debt-cell-descent-max-z-step-m", type=float, default=2.5)
    parser.add_argument("--enable-dynamic-route-high-over-low-descent-hold", action="store_true")
    parser.add_argument("--dynamic-route-high-over-low-descent-hold-z-m", type=float, default=2.5)
    parser.add_argument("--enable-dynamic-route-low-layer-sampled-viewpoint-repair", action="store_true")
    parser.add_argument("--dynamic-route-low-layer-sampled-viewpoint-repair-min-update", type=int, default=144)
    parser.add_argument("--dynamic-route-low-layer-sampled-viewpoint-repair-min-confirmed-count", type=int, default=16)
    parser.add_argument("--dynamic-route-low-layer-sampled-viewpoint-repair-min-info-gain", type=float, default=2.0)
    parser.add_argument("--dynamic-route-low-layer-sampled-viewpoint-repair-max-neutral-regret", type=float, default=1.0)
    parser.add_argument("--dynamic-route-low-layer-sampled-viewpoint-repair-max-agents-per-update", type=int, default=1)
    parser.add_argument(
        "--enable-dynamic-route-semantic-east-high-floor-exception",
        action="store_true",
    )
    parser.add_argument(
        "--dynamic-route-semantic-east-high-floor-min-low-mid-agents",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--dynamic-route-semantic-east-high-floor-min-update",
        type=int,
        default=0,
    )
    parser.add_argument("--enable-dynamic-route-sequential-occupancy-update", action="store_true")
    parser.add_argument(
        "--enable-dynamic-route-coverage-floor-guard",
        action="store_true",
        help=(
            "Forward the target-free low/mid coverage-floor guard to the live "
            "dynamic reseed runner. This is a repair probe flag, not a default."
        ),
    )
    parser.add_argument("--dynamic-route-coverage-floor-min-low-mid-agents", type=int, default=0)
    parser.add_argument(
        "--enable-dynamic-route-no-regret-public-utility-gate",
        action="store_true",
        help=(
            "Forward the target-free no-regret public utility selector to the "
            "live dynamic reseed runner."
        ),
    )
    parser.add_argument("--dynamic-route-no-regret-public-utility-min-margin", type=float, default=0.0)
    parser.add_argument("--dynamic-route-no-regret-public-utility-max-regret", type=float, default=0.0)
    parser.add_argument("--dynamic-route-no-regret-public-utility-max-regret-ratio", type=float, default=0.0)
    parser.add_argument("--max-rows", type=int, default=0, help="0 means all planned rows.")
    parser.add_argument("--row-start-index", type=int, default=0, help="Inclusive planned row index for batch execution.")
    parser.add_argument("--row-end-index", type=int, default=0, help="Exclusive planned row index; 0 means the end.")
    parser.add_argument(
        "--resume-existing",
        action="store_true",
        help="Reuse an existing row gate/summary instead of rerunning that row.",
    )
    parser.add_argument(
        "--aggregate-existing",
        action="store_true",
        help="Aggregate every existing row under output-dir, not only rows selected in this invocation.",
    )
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help=(
            "Read-only aggregation mode. Load existing row_summary.json files "
            "and never launch Isaac rows, even when a selected row is missing."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--row-timeout-sec", type=int, default=1800)
    parser.add_argument("--policy-updates", type=int, default=220)
    parser.add_argument("--steps-per-update", type=int, default=80)
    parser.add_argument("--settle-steps", type=int, default=80)
    parser.add_argument("--telemetry-stride-updates", type=int, default=1)
    parser.add_argument("--waypoint-max-updates", type=int, default=10)
    parser.add_argument("--enable-distance-aware-public-route-timeout", action="store_true")
    parser.add_argument("--distance-aware-public-route-timeout-margin-updates", type=int, default=2)
    parser.add_argument("--distance-aware-public-route-timeout-max-updates", type=int, default=0)
    parser.add_argument("--enable-fov-aware-public-cell-observation", action="store_true")
    parser.add_argument(
        "--public-cell-observation-mode",
        choices=["radius", "fov_or_arrival", "arrival_only"],
        default="radius",
    )
    parser.add_argument("--coverage-scan-window-cells", type=int, default=104)
    parser.add_argument(
        "--coverage-segment-anchor",
        choices=["start", "center", "end", "directional"],
        default="start",
    )
    parser.add_argument(
        "--coverage-segment-direction",
        choices=["forward", "backward", "split_high_backward"],
        default="split_high_backward",
    )
    parser.add_argument("--coverage-curriculum-alpha", type=float, default=0.95)
    parser.add_argument("--actor-command-residual-gain-m", type=float, default=0.10)
    parser.add_argument(
        "--live-descriptor-mode",
        choices=["coverage", "adaptive_pool", "token_index"],
        default="coverage",
        help=(
            "Forwarded to the live runner. coverage keeps the legacy fixed "
            "COVERAGE_DESC path; adaptive_pool makes proposed sample a feasible "
            "descriptor token by seed; token_index fixes an explicit descriptor."
        ),
    )
    parser.add_argument("--live-descriptor-pool-size", type=int, default=16)
    parser.add_argument("--live-descriptor-pool-seed", type=int, default=20260630)
    parser.add_argument("--live-descriptor-token-index", type=int, default=-1)
    parser.add_argument(
        "--t32-descriptor-cell-ranker-checkpoint",
        default="",
        help=(
            "Optional T32 descriptor-conditioned high-level public-cell ranker "
            "checkpoint. Only used when route-start ranker authority is enabled."
        ),
    )
    parser.add_argument(
        "--enable-t32-descriptor-cell-ranker-route-starts",
        action="store_true",
        help=(
            "Forward the descriptor-conditioned T32 public-cell ranker to the "
            "live runner for proposed-family initial route starts. Legacy "
            "diagnostic only; new Phase03 uses candidate-action Actor selection."
        ),
    )
    parser.add_argument(
        "--enable-t32-candidate-action-actor-route-starts",
        action="store_true",
        help=(
            "Forward the new Phase03 candidate-action route-start selector to "
            "the live runner. Heuristics/rankers become candidate sources."
        ),
    )
    parser.add_argument("--t32-candidate-actor-checkpoint", default="")
    parser.add_argument(
        "--t32-candidate-action-selector",
        choices=["actor_off", "actor_on", "forced"],
        default="actor_off",
    )
    parser.add_argument(
        "--t32-candidate-action-runtime-selector",
        choices=["", "actor_off", "actor_on", "forced"],
        default="",
    )
    parser.add_argument(
        "--enable-t32-candidate-action-actor-post-confirm",
        action="store_true",
        help=(
            "Route public post-confirm releases through the shared candidate-action "
            "builder with decision_context=post_confirm."
        ),
    )
    parser.add_argument(
        "--t32-candidate-action-post-confirm-selector",
        choices=["", "actor_off", "actor_on", "forced"],
        default="",
    )
    parser.add_argument("--t32-candidate-action-post-confirm-eligibility-artifact", default="")
    parser.add_argument(
        "--t32-candidate-action-post-confirm-missing-actor-policy",
        choices=["fail_closed", "heuristic_fallback"],
        default="fail_closed",
        help="Actor-on post-confirm fails closed unless an explicit fallback is preregistered.",
    )
    parser.add_argument("--t32-forced-candidate-action-id", default="")
    parser.add_argument("--t32-forced-candidate-action-index", type=int, default=-1)
    parser.add_argument("--t32-forced-candidate-set-hash", default="")
    parser.add_argument("--t32-forced-decision-update-index", type=int, default=-1)
    parser.add_argument("--t32-forced-all-decisions", action="store_true")
    parser.add_argument("--t32-candidate-action-top-k-per-source", type=int, default=8)
    parser.add_argument("--t32-candidate-action-max-candidates", type=int, default=128)
    parser.add_argument("--t32-candidate-action-ranker-top-k-per-agent", type=int, default=16)
    parser.add_argument("--t32-candidate-action-heuristic-rank-guard-max-rank", type=int, default=0)
    parser.add_argument("--enable-t32-candidate-action-actor-runtime-retask", action="store_true")
    parser.add_argument("--t32-candidate-action-runtime-period-updates", type=int, default=24)
    parser.add_argument("--t32-candidate-action-runtime-min-age-updates", type=int, default=0)
    parser.add_argument(
        "--t32-candidate-action-runtime-age-source",
        choices=["waypoint", "route_chain"],
        default="waypoint",
    )
    parser.add_argument("--t32-candidate-action-runtime-max-decisions", type=int, default=8)
    parser.add_argument("--t32-candidate-action-runtime-heuristic-rank-guard-max-rank", type=int, default=0)
    parser.add_argument("--t32-candidate-action-runtime-agent-cooldown-decisions", type=int, default=0)
    parser.add_argument("--t32-descriptor-cell-ranker-max-agents", type=int, default=8)
    parser.add_argument("--t32-descriptor-cell-ranker-min-xy-spread-m", type=float, default=0.0)
    parser.add_argument("--t32-descriptor-cell-ranker-max-same-z-layer-agents", type=int, default=0)
    parser.add_argument("--t32-descriptor-cell-ranker-max-base-xy-shift-m", type=float, default=0.0)
    parser.add_argument("--t32-descriptor-cell-ranker-max-base-z-shift-m", type=float, default=0.0)
    parser.add_argument("--t32-descriptor-cell-ranker-min-probability", type=float, default=0.0)
    parser.add_argument("--t32-descriptor-cell-ranker-min-relative-probability", type=float, default=0.0)
    parser.add_argument("--t32-descriptor-cell-ranker-max-cell-rank", type=int, default=0)
    parser.add_argument("--t32-descriptor-cell-ranker-min-base-score-margin", type=float, default=0.0)
    parser.add_argument(
        "--t32-descriptor-override-ranker-checkpoint",
        default="",
        help=(
            "Optional state-aware T32 descriptor override ranker checkpoint. "
            "Uses the same route-start authority limits as the cell ranker."
        ),
    )
    parser.add_argument(
        "--enable-t32-descriptor-override-ranker-route-starts",
        action="store_true",
        help=(
            "Forward the state-aware descriptor override ranker to the live runner "
            "for proposed-family initial route starts."
        ),
    )
    parser.add_argument("--max-setpoint-step-m", type=float, default=1.75)
    parser.add_argument("--max-z-step-m", type=float, default=0.70)
    parser.add_argument("--target-confirmation-max-z-step-m", type=float, default=1.20)
    parser.add_argument("--waypoint-arrival-radius-m", type=float, default=3.0)
    parser.add_argument("--waypoint-arrival-z-radius-m", type=float, default=1.75)
    parser.add_argument("--z-values-m", nargs="*", type=float, default=[9.0, 11.0, 13.0, 15.0])
    parser.add_argument("--enable-public-frontier-staggered-cells", action="store_true")
    parser.add_argument("--enable-public-frontier-serpentine-order", action="store_true")
    parser.add_argument("--public-frontier-staggered-fraction", type=float, default=0.5)
    parser.add_argument("--target-confirmation-radius-m", type=float, default=3.0)
    parser.add_argument("--target-confirmation-z-radius-m", type=float, default=2.0)
    parser.add_argument("--target-confirmation-standoff-xy-m", type=float, default=1.25)
    parser.add_argument("--target-confirmation-standoff-z-m", type=float, default=0.8)
    parser.add_argument("--public-path-clearance-m", type=float, default=0.50)
    parser.add_argument("--route-graph-clearance-m", type=float, default=0.50)
    parser.add_argument("--local-safety-clearance-m", type=float, default=0.50)
    parser.add_argument("--trajectory-segment-clearance-m", type=float, default=0.50)
    parser.add_argument(
        "--line-of-sight-geometry-source",
        choices=["full_city_motion_boxes", "legacy_visual_blocking_boxes", "opening_aware_los"],
        default="full_city_motion_boxes",
    )
    parser.add_argument(
        "--public-route-geometry-source",
        choices=["full_city_motion_boxes", "legacy_visual_blocking_boxes", "opening_aware_route_graph_costs"],
        default="full_city_motion_boxes",
    )
    parser.add_argument("--opening-aware-geometry-dir", type=str, default="")
    parser.add_argument("--enable-post-confirm-preserve-active-public-goal", action="store_true")
    parser.add_argument("--post-confirm-preserve-active-public-goal-max-count", type=int, default=2)
    parser.add_argument("--post-confirm-preserve-active-public-goal-min-info-gain", type=float, default=2.0)
    parser.add_argument("--post-confirm-preserve-active-public-goal-max-distance-m", type=float, default=45.0)
    parser.add_argument("--enable-post-confirm-active-public-goal-near-arrival-bypass", action="store_true")
    parser.add_argument("--post-confirm-active-public-goal-near-arrival-bypass-distance-m", type=float, default=12.0)
    parser.add_argument(
        "--enable-post-confirm-active-public-goal-frontier-commitment-exception",
        action="store_true",
    )
    parser.add_argument("--post-confirm-preserve-active-public-goal-min-confirmed-count", type=int, default=0)
    parser.add_argument("--enable-post-confirm-active-public-goal-reseed-protection", action="store_true")
    parser.add_argument("--post-confirm-active-public-goal-reseed-protection-max-age-updates", type=int, default=0)
    parser.add_argument("--enable-post-confirm-preserve-active-public-goal-chain-source", action="store_true")
    parser.add_argument("--enable-dynamic-route-persistence-floor-soft-lateral-reseed", action="store_true")
    parser.add_argument("--route-graph-inflation-radius-m", type=float, default=0.0)
    parser.add_argument("--route-graph-inflation-cost-scale", type=float, default=0.0)
    parser.add_argument("--route-graph-inflation-decay", type=float, default=4.0)
    parser.add_argument("--route-graph-inflation-sample-count", type=int, default=5)
    parser.add_argument("--city-max-linear-velocity-mps", type=float, default=12.0)
    parser.add_argument("--city-max-angular-velocity-rps", type=float, default=60.0)
    parser.add_argument("--volume-safety-margin-xy-m", type=float, default=2.0)
    parser.add_argument("--volume-safety-margin-z-min-m", type=float, default=1.0)
    parser.add_argument("--volume-safety-margin-z-max-m", type=float, default=0.5)
    parser.add_argument("--public-waypoint-standoff-xy-m", type=float, default=0.85)
    parser.add_argument("--public-waypoint-standoff-z-layer-m", type=float, default=0.22)
    parser.add_argument("--inter-agent-deconfliction-radius-m", type=float, default=1.75)
    parser.add_argument("--inter-agent-deconfliction-passes", type=int, default=4)
    parser.add_argument("--public-cell-agent-spacing-m", type=float, default=3.00)
    parser.add_argument("--enable-public-cell-spacing-near-arrival-protection", action="store_true")
    parser.add_argument("--public-cell-spacing-near-arrival-protection-xy-m", type=float, default=8.0)
    parser.add_argument("--public-cell-spacing-near-arrival-protection-z-m", type=float, default=2.5)
    parser.add_argument("--min-unique-route-sequences", type=int, default=8)
    parser.add_argument("--frontier-utility-gain-weight", type=float, default=1.0)
    parser.add_argument("--frontier-utility-distance-cost", type=float, default=0.08)
    parser.add_argument("--frontier-utility-north-progress-weight", type=float, default=0.02)
    parser.add_argument("--frontier-utility-mid-altitude-bonus", type=float, default=1.0)
    parser.add_argument("--frontier-utility-upper-altitude-bonus", type=float, default=1.5)
    parser.add_argument("--frontier-utility-roof-altitude-bonus", type=float, default=1.0)
    parser.add_argument("--frontier-utility-reserved-spacing-weight", type=float, default=0.0)
    return parser


def _all_planned_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    phases = list(args.coverage_seed_phases) or [0]
    rows: list[dict[str, Any]] = []
    for seed_index, seed in enumerate(args.seeds):
        for repeat in args.repeats:
            for method in args.methods:
                phase = int(phases[(seed_index + int(repeat)) % len(phases)])
                rows.append(
                    {
                        "row_index": len(rows),
                        "seed": int(seed),
                        "repeat": int(repeat),
                        "method": str(method),
                        "coverage_seed_phase_cells": int(phase),
                        "smoke_seed": int(seed) + int(repeat) * 1000,
                    }
                )
    return rows


def _planned_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = _all_planned_rows(args)
    max_rows = int(args.max_rows)
    row_start = max(0, int(getattr(args, "row_start_index", 0)))
    row_end_arg = int(getattr(args, "row_end_index", 0))
    row_end = row_end_arg if row_end_arg > 0 else len(rows)
    rows = rows[row_start : min(len(rows), max(row_start, row_end))]
    if max_rows > 0:
        rows = rows[:max_rows]
    return rows


def _row_dir(output_dir: Path, row: dict[str, Any]) -> Path:
    return output_dir / (
        f"row_{int(row['row_index']):03d}_{row['method']}"
        f"_seed_{int(row['seed'])}_repeat_{int(row['repeat'])}"
    )


def _resolve_manifest_for_row(args: argparse.Namespace, row: dict[str, Any], *, role: str) -> Path:
    root_arg = str(getattr(args, "target_manifest_root", "") or "").strip()
    target_count = int(getattr(args, "target_count", 0) or 0)
    if root_arg and target_count > 0:
        seed = int(row["seed"])
        target_tag = f"T{target_count:02d}"
        path = (
            Path(root_arg)
            / f"{target_tag}_seed{seed}"
            / f"target_density_{target_tag}_seed{seed}_{role}_manifest.json"
        )
        if not path.exists():
            raise FileNotFoundError(f"Missing row-specific {role} manifest: {path}")
        return path.resolve()
    attr = "public_manifest" if role == "public" else "hidden_manifest"
    return Path(getattr(args, attr)).resolve()


def _validate_target_density_preflight(args: argparse.Namespace) -> dict[str, Any]:
    root_arg = str(getattr(args, "target_manifest_root", "") or "").strip()
    target_count = int(getattr(args, "target_count", 0) or 0)
    if not (root_arg and target_count > 0):
        return {
            "target_density_preflight_enabled": False,
            "target_density_preflight_status": "not_applicable",
        }

    root = Path(root_arg)
    if not root.is_absolute():
        root = (ROOT / root).resolve()
    manifest_index = root / "manifest_index.json"
    if not manifest_index.exists():
        raise FileNotFoundError(f"Missing target-density manifest_index.json: {manifest_index}")

    payload = _read_json(manifest_index)
    gate_status = str(payload.get("gate_status") or "")
    if gate_status != "pass_static_generation":
        raise RuntimeError(f"Target-density manifest index is not static-pass: {manifest_index} gate={gate_status}")

    constraints = payload.get("constraints") if isinstance(payload.get("constraints"), dict) else {}
    target_counts = [int(value) for value in payload.get("target_counts") or []]
    if target_count not in target_counts:
        raise RuntimeError(
            f"Requested target-count T{target_count:02d} not present in manifest index {manifest_index}: {target_counts}"
        )

    target_ground_mode = str(constraints.get("target_ground_mode") or "global_median")
    placement_filter = bool(constraints.get("enforce_target_placement_audit_filter", False))
    legacy_escape = bool(getattr(args, "allow_legacy_high_density_target_manifests", False))
    if target_count >= 32 and not legacy_escape:
        if target_ground_mode != "local_drivable_surface" or not placement_filter:
            raise RuntimeError(
                "Refusing T32+ target-density manifest without local-ground placement contract. "
                f"manifest_index={manifest_index} target_ground_mode={target_ground_mode!r} "
                f"enforce_target_placement_audit_filter={placement_filter!r}. "
                "Regenerate with --target-ground-mode local_drivable_surface "
                "and --enforce-target-placement-audit-filter, or pass "
                "--allow-legacy-high-density-target-manifests for diagnostic-only reproduction."
            )

    return {
        "target_density_preflight_enabled": True,
        "target_density_preflight_status": "pass",
        "target_density_manifest_index": str(manifest_index),
        "target_density_manifest_index_gate_status": gate_status,
        "target_density_target_ground_mode": target_ground_mode,
        "target_density_enforce_target_placement_audit_filter": placement_filter,
        "target_density_legacy_high_density_escape_enabled": legacy_escape,
    }


def _live_command(args: argparse.Namespace, row: dict[str, Any], row_dir: Path) -> list[str]:
    public_manifest = _resolve_manifest_for_row(args, row, role="public")
    hidden_manifest = _resolve_manifest_for_row(args, row, role="hidden")
    live_args = [
        "--matrix-row-mode",
        "--live-method",
        str(row["method"]),
        "--public-manifest",
        str(public_manifest),
        "--hidden-manifest",
        str(hidden_manifest),
        "--e8g-gate",
        str(Path(args.e8g_gate).resolve()),
        "--e8j-gate",
        str(Path(args.e8j_gate).resolve()),
        "--output-dir",
        str(row_dir),
        "--smoke-seed",
        str(int(row["smoke_seed"])),
        "--coverage-seed-phase-cells",
        str(int(row["coverage_seed_phase_cells"])),
        "--coverage-seed-phase-cap-cells",
        str(int(args.coverage_seed_phase_cap_cells)),
        *(
            ["--enable-descriptor-utility-route-bias"]
            if bool(args.enable_descriptor_utility_route_bias)
            else []
        ),
        *(
            [
                "--enable-post-confirm-sentinel-reassignment",
                "--post-confirm-sentinel-mode",
                str(args.post_confirm_sentinel_mode),
                "--post-confirm-sentinel-hold-updates",
                str(int(args.post_confirm_sentinel_hold_updates)),
                "--post-confirm-sentinel-coverage-retention-max-distance-m",
                str(float(args.post_confirm_sentinel_coverage_retention_max_distance_m)),
                "--post-confirm-sentinel-coverage-retention-min-info-gain",
                str(float(args.post_confirm_sentinel_coverage_retention_min_info_gain)),
                "--post-confirm-sentinel-coverage-retention-sector-weight",
                str(float(args.post_confirm_sentinel_coverage_retention_sector_weight)),
                *(
                    ["--enable-post-confirm-sentinel-coverage-retention-fallback"]
                    if bool(args.enable_post_confirm_sentinel_coverage_retention_fallback)
                    else []
                ),
                        *(
                            [
                                "--enable-post-confirm-sentinel-semantic-authority-gate",
                                "--post-confirm-sentinel-semantic-min-spread",
                        str(float(args.post_confirm_sentinel_semantic_min_spread)),
                        "--post-confirm-sentinel-semantic-min-coverage",
                        str(float(args.post_confirm_sentinel_semantic_min_coverage)),
                        "--post-confirm-sentinel-semantic-max-revisit",
                        str(float(args.post_confirm_sentinel_semantic_max_revisit)),
                        "--post-confirm-sentinel-semantic-min-scout",
                        str(float(args.post_confirm_sentinel_semantic_min_scout)),
                        "--post-confirm-sentinel-semantic-max-neutral-regret",
                        str(float(args.post_confirm_sentinel_semantic_max_neutral_regret)),
                        "--post-confirm-sentinel-semantic-max-overrides",
                        str(int(args.post_confirm_sentinel_semantic_max_overrides)),
                    ]
                            if bool(args.enable_post_confirm_sentinel_semantic_authority_gate)
                            else []
                        ),
                        *(
                            ["--enable-post-confirm-sentinel-route-tail-reservation"]
                            if bool(args.enable_post_confirm_sentinel_route_tail_reservation)
                            else []
                        ),
                    ]
                    if bool(args.enable_post_confirm_sentinel_reassignment)
                    else []
                ),
        *(
            [
                "--enable-post-confirm-preserve-active-public-goal",
                "--post-confirm-preserve-active-public-goal-max-count",
                str(int(args.post_confirm_preserve_active_public_goal_max_count)),
                "--post-confirm-preserve-active-public-goal-min-info-gain",
                str(float(args.post_confirm_preserve_active_public_goal_min_info_gain)),
                "--post-confirm-preserve-active-public-goal-max-distance-m",
                str(float(args.post_confirm_preserve_active_public_goal_max_distance_m)),
                *(
                    [
                        "--enable-post-confirm-active-public-goal-near-arrival-bypass",
                        "--post-confirm-active-public-goal-near-arrival-bypass-distance-m",
                        str(float(args.post_confirm_active_public_goal_near_arrival_bypass_distance_m)),
                    ]
                    if bool(args.enable_post_confirm_active_public_goal_near_arrival_bypass)
                    else []
                ),
                *(
                    ["--enable-post-confirm-active-public-goal-frontier-commitment-exception"]
                    if bool(
                        args.enable_post_confirm_active_public_goal_frontier_commitment_exception
                    )
                    else []
                ),
                "--post-confirm-preserve-active-public-goal-min-confirmed-count",
                str(int(args.post_confirm_preserve_active_public_goal_min_confirmed_count)),
            ]
            if bool(args.enable_post_confirm_preserve_active_public_goal)
            and str(row["method"]) == "proposed_descriptor_conditioned_qd_rl"
            else []
        ),
        *(
            [
                "--enable-post-confirm-active-public-goal-reseed-protection",
                "--post-confirm-active-public-goal-reseed-protection-max-age-updates",
                str(int(args.post_confirm_active_public_goal_reseed_protection_max_age_updates)),
            ]
            if bool(args.enable_post_confirm_active_public_goal_reseed_protection)
            and str(row["method"]) == "proposed_descriptor_conditioned_qd_rl"
            else []
        ),
        *(
            ["--enable-post-confirm-preserve-active-public-goal-chain-source"]
            if bool(args.enable_post_confirm_preserve_active_public_goal_chain_source)
            and str(row["method"]) == "proposed_descriptor_conditioned_qd_rl"
            else []
        ),
        *(
            ["--enable-descriptor-sector-route-balance"]
            if bool(args.enable_descriptor_sector_route_balance)
            else []
        ),
        *(
            ["--enable-proposed-neutral-public-sweep-base"]
            if bool(args.enable_proposed_neutral_public_sweep_base)
            and str(row["method"])
            in {
                "proposed_descriptor_conditioned_qd_rl",
                "proposed_no_desc",
                "proposed_shuffled_desc",
            }
            else []
        ),
        *(
            ["--enable-actor-frontier-route-starts"]
            if bool(args.enable_actor_frontier_route_starts)
            else []
        ),
        *(
            [
                "--enable-route-level-teacher",
                "--route-level-teacher-artifact",
                str(Path(args.route_level_teacher_artifact).resolve()),
            ]
            if bool(args.enable_route_level_teacher)
            and str(row["method"]) == "proposed_descriptor_conditioned_qd_rl"
            else []
        ),
        *(
            [
                "--enable-dynamic-public-route-reseed",
                *(
                    ["--enable-dynamic-reseed-for-descriptor-ablations"]
                    if bool(args.enable_dynamic_reseed_for_descriptor_ablations)
                    else []
                ),
                "--dynamic-route-reseed-period-updates",
                str(int(args.dynamic_route_reseed_period_updates)),
                "--dynamic-route-reseed-min-age-updates",
                str(int(args.dynamic_route_reseed_min_age_updates)),
                "--dynamic-route-reseed-max-agents",
                str(int(args.dynamic_route_reseed_max_agents)),
                "--dynamic-route-reseed-persistent-agent-floor",
                str(int(args.dynamic_route_reseed_persistent_agent_floor)),
                "--dynamic-route-reseed-persistent-agent-selection",
                str(args.dynamic_route_reseed_persistent_agent_selection),
                *(
                    [
                        "--enable-public-route-prefix-continuity-protection",
                        "--public-route-prefix-continuity-max-tail-cells",
                        str(int(args.public_route_prefix_continuity_max_tail_cells)),
                    ]
                    if bool(args.enable_public_route_prefix_continuity_protection)
                    else []
                ),
                *(
                    [
                        "--enable-public-schedule-local-continuity-lookahead",
                        "--public-schedule-local-continuity-lookahead-cells",
                        str(int(args.public_schedule_local_continuity_lookahead_cells)),
                        "--public-schedule-local-continuity-min-cost-ratio",
                        str(float(args.public_schedule_local_continuity_min_cost_ratio)),
                    ]
                    if bool(args.enable_public_schedule_local_continuity_lookahead)
                    else []
                ),
                *(
                    ["--enable-descriptor-workload-segment-retasking"]
                    if bool(args.enable_descriptor_workload_segment_retasking)
                    else []
                ),
                "--dynamic-route-reseed-no-discovery-updates",
                str(int(args.dynamic_route_reseed_no_discovery_updates)),
                "--dynamic-route-reseed-min-info-gain",
                str(float(args.dynamic_route_reseed_min_info_gain)),
                "--dynamic-route-descriptor-residual-scale",
                str(float(args.dynamic_route_descriptor_residual_scale)),
                *(
                    [
                        "--enable-dynamic-route-frontier-debt",
                        "--dynamic-route-frontier-debt-weight",
                        str(float(args.dynamic_route_frontier_debt_weight)),
                        "--dynamic-route-frontier-debt-xy-bins",
                        str(int(args.dynamic_route_frontier_debt_xy_bins)),
                    ]
                    if bool(args.enable_dynamic_route_frontier_debt)
                    else []
                ),
                *(
                    [
                        "--enable-dynamic-route-coverage-retention-telemetry",
                        "--dynamic-route-coverage-retention-min-priority",
                        str(float(args.dynamic_route_coverage_retention_min_priority)),
                        "--dynamic-route-coverage-retention-max-neutral-regret",
                        str(float(args.dynamic_route_coverage_retention_max_neutral_regret)),
                        "--dynamic-route-coverage-retention-tail-queue-max-neutral-regret",
                        str(float(args.dynamic_route_coverage_retention_tail_queue_max_neutral_regret)),
                        "--dynamic-route-coverage-retention-tail-queue-max-route-length-m",
                        str(float(args.dynamic_route_coverage_retention_tail_queue_max_route_length_m)),
                        "--dynamic-route-coverage-retention-min-update",
                        str(int(args.dynamic_route_coverage_retention_min_update)),
                        "--dynamic-route-coverage-retention-min-no-discovery-updates",
                        str(int(args.dynamic_route_coverage_retention_min_no_discovery_updates)),
                        "--dynamic-route-coverage-retention-distance-cost",
                        str(float(args.dynamic_route_coverage_retention_distance_cost)),
                        "--dynamic-route-coverage-retention-sector-weight",
                        str(float(args.dynamic_route_coverage_retention_sector_weight)),
                    ]
                    if bool(args.enable_dynamic_route_coverage_retention_telemetry)
                    or bool(args.enable_dynamic_route_coverage_retention_authority)
                    or bool(args.enable_dynamic_route_coverage_retention_tail_queue)
                    else []
                ),
                *(
                    ["--enable-dynamic-route-coverage-retention-authority"]
                    if bool(args.enable_dynamic_route_coverage_retention_authority)
                    else []
                ),
                *(
                    ["--enable-dynamic-route-coverage-retention-tail-queue"]
                    if bool(args.enable_dynamic_route_coverage_retention_tail_queue)
                    else []
                ),
                *(
                    [
                        "--enable-dynamic-route-semantic-volume-debt",
                        "--dynamic-route-semantic-volume-debt-weight",
                        str(float(args.dynamic_route_semantic_volume_debt_weight)),
                        "--dynamic-route-semantic-volume-debt-xy-bins",
                        str(int(args.dynamic_route_semantic_volume_debt_xy_bins)),
                        "--dynamic-route-semantic-volume-debt-z-bins",
                        str(int(args.dynamic_route_semantic_volume_debt_z_bins)),
                        "--dynamic-route-semantic-volume-min-spread",
                        str(float(args.dynamic_route_semantic_volume_min_spread)),
                        "--dynamic-route-semantic-volume-min-coverage",
                        str(float(args.dynamic_route_semantic_volume_min_coverage)),
                        "--dynamic-route-semantic-volume-max-revisit",
                        str(float(args.dynamic_route_semantic_volume_max_revisit)),
                        "--dynamic-route-semantic-volume-min-scout",
                        str(float(args.dynamic_route_semantic_volume_min_scout)),
                        "--dynamic-route-semantic-volume-revisit-window-updates",
                        str(int(args.dynamic_route_semantic_volume_revisit_window_updates)),
                        "--dynamic-route-semantic-volume-revisit-penalty",
                        str(float(args.dynamic_route_semantic_volume_revisit_penalty)),
                        "--dynamic-route-semantic-volume-cumulative-revisit-weight",
                        str(float(args.dynamic_route_semantic_volume_cumulative_revisit_weight)),
                        "--dynamic-route-semantic-volume-east-high-bonus-weight",
                        str(float(args.dynamic_route_semantic_volume_east_high_bonus_weight)),
                        "--dynamic-route-semantic-volume-east-high-max-neutral-regret",
                        str(float(args.dynamic_route_semantic_volume_east_high_max_neutral_regret)),
                        "--dynamic-route-semantic-descriptor-public-info-max-neutral-regret",
                        str(float(args.dynamic_route_semantic_descriptor_public_info_max_neutral_regret)),
                        *(
                            ["--enable-dynamic-route-semantic-east-high-info-gain-guard"]
                            if bool(args.enable_dynamic_route_semantic_east_high_info_gain_guard)
                            else []
                        ),
                        *(
                            [
                                "--enable-dynamic-route-semantic-east-high-tail-queue",
                                "--dynamic-route-semantic-east-high-tail-queue-min-update",
                                str(int(args.dynamic_route_semantic_east_high_tail_queue_min_update)),
                                "--dynamic-route-semantic-east-high-tail-queue-min-priority",
                                str(float(args.dynamic_route_semantic_east_high_tail_queue_min_priority)),
                                "--dynamic-route-semantic-east-high-tail-queue-max-per-row",
                                str(int(args.dynamic_route_semantic_east_high_tail_queue_max_per_row)),
                                "--dynamic-route-semantic-east-high-tail-queue-max-route-length-m",
                                str(float(args.dynamic_route_semantic_east_high_tail_queue_max_route_length_m)),
                                "--dynamic-route-semantic-east-high-tail-queue-distance-timeout-max-updates",
                                str(
                                    int(
                                        args.dynamic_route_semantic_east_high_tail_queue_distance_timeout_max_updates
                                    )
                                ),
                                *(
                                    [
                                        "--enable-dynamic-route-semantic-east-high-local-cluster",
                                        "--dynamic-route-semantic-east-high-local-cluster-size",
                                        str(int(args.dynamic_route_semantic_east_high_local_cluster_size)),
                                        "--dynamic-route-semantic-east-high-local-cluster-radius-m",
                                        str(float(args.dynamic_route_semantic_east_high_local_cluster_radius_m)),
                                        "--dynamic-route-semantic-east-high-local-cluster-max-per-row",
                                        str(int(args.dynamic_route_semantic_east_high_local_cluster_max_per_row)),
                                        *(
                                            [
                                                "--enable-dynamic-route-semantic-east-high-local-cluster-source-tail"
                                            ]
                                            if bool(
                                                args.enable_dynamic_route_semantic_east_high_local_cluster_source_tail
                                            )
                                            else []
                                        ),
                                        *(
                                            [
                                                "--enable-dynamic-route-semantic-east-high-suppressed-source-prefix",
                                                "--dynamic-route-semantic-east-high-suppressed-source-prefix-max-cells",
                                                str(
                                                    int(
                                                        args.dynamic_route_semantic_east_high_suppressed_source_prefix_max_cells
                                                    )
                                                ),
                                                "--dynamic-route-semantic-east-high-suppressed-source-prefix-max-route-length-m",
                                                str(
                                                    float(
                                                        args.dynamic_route_semantic_east_high_suppressed_source_prefix_max_route_length_m
                                                    )
                                                ),
                                            ]
                                            if bool(
                                                args.enable_dynamic_route_semantic_east_high_suppressed_source_prefix
                                            )
                                            else []
                                        ),
                                    ]
                                    if bool(args.enable_dynamic_route_semantic_east_high_local_cluster)
                                    else []
                                ),
                                *(
                                    ["--enable-post-confirm-preserve-semantic-east-high-tail-queue"]
                                    if bool(args.enable_post_confirm_preserve_semantic_east_high_tail_queue)
                                    else []
                                ),
                                *(
                                    [
                                        "--enable-post-confirm-preserve-active-semantic-east-high-goal",
                                        "--post-confirm-preserve-active-semantic-east-high-goal-max-count",
                                        str(int(args.post_confirm_preserve_active_semantic_east_high_goal_max_count)),
                                    ]
                                    if bool(args.enable_post_confirm_preserve_active_semantic_east_high_goal)
                                    else []
                                ),
                            ]
                            if bool(args.enable_dynamic_route_semantic_east_high_tail_queue)
                            else []
                        ),
                        "--dynamic-route-semantic-volume-low-altitude-bonus-weight",
                        str(float(args.dynamic_route_semantic_volume_low_altitude_bonus_weight)),
                        "--dynamic-route-semantic-volume-low-altitude-max-neutral-regret",
                        str(float(args.dynamic_route_semantic_volume_low_altitude_max_neutral_regret)),
                        *(
                            [
                                "--enable-dynamic-route-high-over-low-revisit-telemetry",
                                "--dynamic-route-high-over-low-revisit-overflight-xy-radius-m",
                                str(float(args.dynamic_route_high_over_low_revisit_overflight_xy_radius_m)),
                                "--dynamic-route-high-over-low-revisit-min-z-gap-m",
                                str(float(args.dynamic_route_high_over_low_revisit_min_z_gap_m)),
                                "--dynamic-route-high-over-low-revisit-standoff-min-xy-m",
                                str(float(args.dynamic_route_high_over_low_revisit_standoff_min_xy_m)),
                                "--dynamic-route-high-over-low-revisit-standoff-max-xy-m",
                                str(float(args.dynamic_route_high_over_low_revisit_standoff_max_xy_m)),
                                "--dynamic-route-high-over-low-revisit-standoff-max-z-gap-m",
                                str(float(args.dynamic_route_high_over_low_revisit_standoff_max_z_gap_m)),
                            ]
                            if bool(args.enable_dynamic_route_high_over_low_revisit_telemetry)
                            else []
                        ),
                        *(
                            [
                                "--enable-dynamic-route-high-over-low-revisit-authority",
                                "--dynamic-route-high-over-low-revisit-authority-min-priority",
                                str(float(args.dynamic_route_high_over_low_revisit_authority_min_priority)),
                                "--dynamic-route-high-over-low-revisit-authority-max-neutral-regret",
                                str(float(args.dynamic_route_high_over_low_revisit_authority_max_neutral_regret)),
                                "--dynamic-route-high-over-low-revisit-authority-min-update",
                                str(int(args.dynamic_route_high_over_low_revisit_authority_min_update)),
                                "--dynamic-route-high-over-low-revisit-authority-min-age-updates",
                                str(int(args.dynamic_route_high_over_low_revisit_authority_min_age_updates)),
                                "--dynamic-route-high-over-low-revisit-debt-cell-descent-max-z-step-m",
                                str(float(args.dynamic_route_high_over_low_revisit_debt_cell_descent_max_z_step_m)),
                                *(
                                    [
                                        "--enable-dynamic-route-high-over-low-descent-hold",
                                        "--dynamic-route-high-over-low-descent-hold-z-m",
                                        str(float(args.dynamic_route_high_over_low_descent_hold_z_m)),
                                    ]
                                    if bool(args.enable_dynamic_route_high_over_low_descent_hold)
                                    else []
                                ),
                            ]
                            if bool(args.enable_dynamic_route_high_over_low_revisit_authority)
                            else []
                        ),
                        *(
                            [
                                "--enable-dynamic-route-low-layer-sampled-viewpoint-repair",
                                "--dynamic-route-low-layer-sampled-viewpoint-repair-min-update",
                                str(int(args.dynamic_route_low_layer_sampled_viewpoint_repair_min_update)),
                                "--dynamic-route-low-layer-sampled-viewpoint-repair-min-confirmed-count",
                                str(int(args.dynamic_route_low_layer_sampled_viewpoint_repair_min_confirmed_count)),
                                "--dynamic-route-low-layer-sampled-viewpoint-repair-min-info-gain",
                                str(float(args.dynamic_route_low_layer_sampled_viewpoint_repair_min_info_gain)),
                                "--dynamic-route-low-layer-sampled-viewpoint-repair-max-neutral-regret",
                                str(float(args.dynamic_route_low_layer_sampled_viewpoint_repair_max_neutral_regret)),
                                "--dynamic-route-low-layer-sampled-viewpoint-repair-max-agents-per-update",
                                str(int(args.dynamic_route_low_layer_sampled_viewpoint_repair_max_agents_per_update)),
                            ]
                            if bool(args.enable_dynamic_route_low_layer_sampled_viewpoint_repair)
                            else []
                        ),
                        *(
                            [
                                "--enable-dynamic-route-semantic-east-high-floor-exception",
                                "--dynamic-route-semantic-east-high-floor-min-low-mid-agents",
                                str(int(args.dynamic_route_semantic_east_high_floor_min_low_mid_agents)),
                                "--dynamic-route-semantic-east-high-floor-min-update",
                                str(int(args.dynamic_route_semantic_east_high_floor_min_update)),
                            ]
                            if bool(args.enable_dynamic_route_semantic_east_high_floor_exception)
                            else []
                        ),
                    ]
                    if bool(args.enable_dynamic_route_semantic_volume_debt)
                    else []
                ),
                *(
                    ["--enable-dynamic-route-sequential-occupancy-update"]
                    if bool(args.enable_dynamic_route_sequential_occupancy_update)
                    else []
                ),
                *(
                    [
                        "--enable-dynamic-route-coverage-floor-guard",
                        "--dynamic-route-coverage-floor-min-low-mid-agents",
                        str(int(args.dynamic_route_coverage_floor_min_low_mid_agents)),
                    ]
                    if bool(args.enable_dynamic_route_coverage_floor_guard)
                    else []
                ),
                *(
                    [
                        "--enable-dynamic-route-no-regret-public-utility-gate",
                        "--dynamic-route-no-regret-public-utility-min-margin",
                        str(float(args.dynamic_route_no_regret_public_utility_min_margin)),
                        "--dynamic-route-no-regret-public-utility-max-regret",
                        str(float(args.dynamic_route_no_regret_public_utility_max_regret)),
                        "--dynamic-route-no-regret-public-utility-max-regret-ratio",
                        str(float(args.dynamic_route_no_regret_public_utility_max_regret_ratio)),
                    ]
                    if bool(args.enable_dynamic_route_no_regret_public_utility_gate)
                    else []
                ),
                *(
                    ["--enable-dynamic-route-persistence-floor-soft-lateral-reseed"]
                    if bool(args.enable_dynamic_route_persistence_floor_soft_lateral_reseed)
                    else []
                ),
            ]
            if bool(args.enable_dynamic_public_route_reseed)
            and (
                str(row["method"]) == "proposed_descriptor_conditioned_qd_rl"
                or (
                    bool(args.enable_dynamic_reseed_for_descriptor_ablations)
                    and str(row["method"]) in {"proposed_no_desc", "proposed_shuffled_desc"}
                )
            )
            else []
        ),
        "--policy-updates",
        str(int(args.policy_updates)),
        "--steps-per-update",
        str(int(args.steps_per_update)),
        "--settle-steps",
        str(int(args.settle_steps)),
        "--telemetry-stride-updates",
        str(int(args.telemetry_stride_updates)),
        "--waypoint-max-updates",
        str(int(args.waypoint_max_updates)),
        *(
            [
                "--enable-distance-aware-public-route-timeout",
                "--distance-aware-public-route-timeout-margin-updates",
                str(int(args.distance_aware_public_route_timeout_margin_updates)),
                "--distance-aware-public-route-timeout-max-updates",
                str(int(args.distance_aware_public_route_timeout_max_updates)),
            ]
            if bool(args.enable_distance_aware_public_route_timeout)
            else []
        ),
        *(
            ["--enable-fov-aware-public-cell-observation"]
            if bool(args.enable_fov_aware_public_cell_observation)
            else []
        ),
        "--public-cell-observation-mode",
        str(args.public_cell_observation_mode),
        "--enable-public-cell-route-planner",
        "--enable-public-path-reassignment",
        "--public-path-clearance-m",
        str(float(args.public_path_clearance_m)),
        "--route-graph-clearance-m",
        str(float(args.route_graph_clearance_m)),
        "--coverage-segment-anchor",
        "directional",
        "--coverage-scan-window-cells",
        str(int(args.coverage_scan_window_cells)),
        "--coverage-segment-direction",
        str(args.coverage_segment_direction),
        "--coverage-curriculum-alpha",
        str(float(args.coverage_curriculum_alpha)),
        "--actor-command-residual-gain-m",
        str(float(args.actor_command_residual_gain_m)),
        "--live-descriptor-mode",
        str(args.live_descriptor_mode),
        "--live-descriptor-pool-size",
        str(int(args.live_descriptor_pool_size)),
        "--live-descriptor-pool-seed",
        str(int(args.live_descriptor_pool_seed)),
        "--live-descriptor-token-index",
        str(int(args.live_descriptor_token_index)),
        *(
            [
                "--enable-t32-candidate-action-actor-route-starts",
                "--t32-candidate-action-selector",
                str(args.t32_candidate_action_selector),
                "--t32-candidate-action-runtime-selector",
                str(args.t32_candidate_action_runtime_selector),
                "--t32-forced-candidate-action-id",
                str(args.t32_forced_candidate_action_id),
                "--t32-forced-candidate-action-index",
                str(int(args.t32_forced_candidate_action_index)),
                "--t32-forced-candidate-set-hash",
                str(args.t32_forced_candidate_set_hash),
                "--t32-forced-decision-update-index",
                str(int(args.t32_forced_decision_update_index)),
                *(["--t32-forced-all-decisions"] if bool(args.t32_forced_all_decisions) else []),
                "--t32-candidate-action-top-k-per-source",
                str(int(args.t32_candidate_action_top_k_per_source)),
                "--t32-candidate-action-max-candidates",
                str(int(args.t32_candidate_action_max_candidates)),
                "--t32-candidate-action-ranker-top-k-per-agent",
                str(int(args.t32_candidate_action_ranker_top_k_per_agent)),
                "--t32-candidate-action-heuristic-rank-guard-max-rank",
                str(int(args.t32_candidate_action_heuristic_rank_guard_max_rank)),
                *(
                    [
                        "--enable-t32-candidate-action-actor-runtime-retask",
                        "--t32-candidate-action-runtime-period-updates",
                        str(int(args.t32_candidate_action_runtime_period_updates)),
                        "--t32-candidate-action-runtime-min-age-updates",
                        str(int(args.t32_candidate_action_runtime_min_age_updates)),
                        "--t32-candidate-action-runtime-age-source",
                        str(args.t32_candidate_action_runtime_age_source),
                        "--t32-candidate-action-runtime-max-decisions",
                        str(int(args.t32_candidate_action_runtime_max_decisions)),
                        "--t32-candidate-action-runtime-heuristic-rank-guard-max-rank",
                        str(int(args.t32_candidate_action_runtime_heuristic_rank_guard_max_rank)),
                        "--t32-candidate-action-runtime-agent-cooldown-decisions",
                        str(int(args.t32_candidate_action_runtime_agent_cooldown_decisions)),
                    ]
                    if bool(args.enable_t32_candidate_action_actor_runtime_retask)
                    else []
                ),
                *(
                    [
                        "--t32-candidate-actor-checkpoint",
                        str(Path(args.t32_candidate_actor_checkpoint).resolve()),
                    ]
                    if str(args.t32_candidate_actor_checkpoint).strip()
                    else []
                ),
                *(
                    [
                        "--t32-descriptor-cell-ranker-checkpoint",
                        str(Path(args.t32_descriptor_cell_ranker_checkpoint).resolve()),
                    ]
                    if str(args.t32_descriptor_cell_ranker_checkpoint).strip()
                    else []
                ),
            ]
            if bool(args.enable_t32_candidate_action_actor_route_starts)
            else []
        ),
        *(
            [
                "--enable-t32-candidate-action-actor-post-confirm",
                "--t32-candidate-action-post-confirm-selector",
                str(args.t32_candidate_action_post_confirm_selector),
                "--t32-candidate-action-post-confirm-missing-actor-policy",
                str(args.t32_candidate_action_post_confirm_missing_actor_policy),
                *(
                    [
                        "--t32-candidate-action-post-confirm-eligibility-artifact",
                        str(Path(args.t32_candidate_action_post_confirm_eligibility_artifact).resolve()),
                    ]
                    if str(args.t32_candidate_action_post_confirm_eligibility_artifact).strip()
                    else []
                ),
            ]
            if bool(args.enable_t32_candidate_action_actor_post_confirm)
            else []
        ),
        *(
            [
                "--t32-descriptor-cell-ranker-checkpoint",
                str(Path(args.t32_descriptor_cell_ranker_checkpoint).resolve()),
                "--enable-t32-descriptor-cell-ranker-route-starts",
                "--t32-descriptor-cell-ranker-max-agents",
                str(int(args.t32_descriptor_cell_ranker_max_agents)),
                "--t32-descriptor-cell-ranker-min-xy-spread-m",
                str(float(args.t32_descriptor_cell_ranker_min_xy_spread_m)),
                "--t32-descriptor-cell-ranker-max-same-z-layer-agents",
                str(int(args.t32_descriptor_cell_ranker_max_same_z_layer_agents)),
                "--t32-descriptor-cell-ranker-max-base-xy-shift-m",
                str(float(args.t32_descriptor_cell_ranker_max_base_xy_shift_m)),
                "--t32-descriptor-cell-ranker-max-base-z-shift-m",
                str(float(args.t32_descriptor_cell_ranker_max_base_z_shift_m)),
                "--t32-descriptor-cell-ranker-min-probability",
                str(float(args.t32_descriptor_cell_ranker_min_probability)),
                "--t32-descriptor-cell-ranker-min-relative-probability",
                str(float(args.t32_descriptor_cell_ranker_min_relative_probability)),
                "--t32-descriptor-cell-ranker-max-cell-rank",
                str(int(args.t32_descriptor_cell_ranker_max_cell_rank)),
                "--t32-descriptor-cell-ranker-min-base-score-margin",
                str(float(args.t32_descriptor_cell_ranker_min_base_score_margin)),
            ]
            if bool(args.enable_t32_descriptor_cell_ranker_route_starts)
            else []
        ),
        *(
            [
                "--t32-descriptor-override-ranker-checkpoint",
                str(Path(args.t32_descriptor_override_ranker_checkpoint).resolve()),
                "--enable-t32-descriptor-override-ranker-route-starts",
                "--t32-descriptor-cell-ranker-max-agents",
                str(int(args.t32_descriptor_cell_ranker_max_agents)),
                "--t32-descriptor-cell-ranker-min-xy-spread-m",
                str(float(args.t32_descriptor_cell_ranker_min_xy_spread_m)),
                "--t32-descriptor-cell-ranker-max-same-z-layer-agents",
                str(int(args.t32_descriptor_cell_ranker_max_same_z_layer_agents)),
                "--t32-descriptor-cell-ranker-max-base-xy-shift-m",
                str(float(args.t32_descriptor_cell_ranker_max_base_xy_shift_m)),
                "--t32-descriptor-cell-ranker-max-base-z-shift-m",
                str(float(args.t32_descriptor_cell_ranker_max_base_z_shift_m)),
                "--t32-descriptor-cell-ranker-min-probability",
                str(float(args.t32_descriptor_cell_ranker_min_probability)),
                "--t32-descriptor-cell-ranker-min-relative-probability",
                str(float(args.t32_descriptor_cell_ranker_min_relative_probability)),
                "--t32-descriptor-cell-ranker-max-cell-rank",
                str(int(args.t32_descriptor_cell_ranker_max_cell_rank)),
            ]
            if bool(args.enable_t32_descriptor_override_ranker_route_starts)
            else []
        ),
        "--max-setpoint-step-m",
        str(float(args.max_setpoint_step_m)),
        "--max-z-step-m",
        str(float(args.max_z_step_m)),
        "--target-confirmation-max-z-step-m",
        str(float(args.target_confirmation_max_z_step_m)),
        "--waypoint-arrival-radius-m",
        str(float(args.waypoint_arrival_radius_m)),
        "--waypoint-arrival-z-radius-m",
        str(float(args.waypoint_arrival_z_radius_m)),
        "--z-values-m",
        *[str(float(value)) for value in args.z_values_m],
        *(
            ["--enable-public-frontier-staggered-cells"]
            if bool(args.enable_public_frontier_staggered_cells)
            else []
        ),
        *(
            ["--enable-public-frontier-serpentine-order"]
            if bool(args.enable_public_frontier_serpentine_order)
            else []
        ),
        "--public-frontier-staggered-fraction",
        str(float(args.public_frontier_staggered_fraction)),
        "--target-confirmation-radius-m",
        str(float(args.target_confirmation_radius_m)),
        "--target-confirmation-z-radius-m",
        str(float(args.target_confirmation_z_radius_m)),
        "--target-confirmation-standoff-xy-m",
        str(float(args.target_confirmation_standoff_xy_m)),
        "--target-confirmation-standoff-z-m",
        str(float(args.target_confirmation_standoff_z_m)),
        "--local-safety-clearance-m",
        str(float(args.local_safety_clearance_m)),
        "--trajectory-segment-clearance-m",
        str(float(args.trajectory_segment_clearance_m)),
        "--line-of-sight-geometry-source",
        str(args.line_of_sight_geometry_source),
        "--public-route-geometry-source",
        str(args.public_route_geometry_source),
        "--opening-aware-geometry-dir",
        str(args.opening_aware_geometry_dir),
        "--route-graph-inflation-radius-m",
        str(float(args.route_graph_inflation_radius_m)),
        "--route-graph-inflation-cost-scale",
        str(float(args.route_graph_inflation_cost_scale)),
        "--route-graph-inflation-decay",
        str(float(args.route_graph_inflation_decay)),
        "--route-graph-inflation-sample-count",
        str(int(args.route_graph_inflation_sample_count)),
        "--city-max-linear-velocity-mps",
        str(float(args.city_max_linear_velocity_mps)),
        "--city-max-angular-velocity-rps",
        str(float(args.city_max_angular_velocity_rps)),
        "--volume-safety-margin-xy-m",
        str(float(args.volume_safety_margin_xy_m)),
        "--volume-safety-margin-z-min-m",
        str(float(args.volume_safety_margin_z_min_m)),
        "--volume-safety-margin-z-max-m",
        str(float(args.volume_safety_margin_z_max_m)),
        "--public-waypoint-standoff-xy-m",
        str(float(args.public_waypoint_standoff_xy_m)),
        "--public-waypoint-standoff-z-layer-m",
        str(float(args.public_waypoint_standoff_z_layer_m)),
        "--inter-agent-deconfliction-radius-m",
        str(float(args.inter_agent_deconfliction_radius_m)),
        "--inter-agent-deconfliction-passes",
        str(int(args.inter_agent_deconfliction_passes)),
        "--public-cell-agent-spacing-m",
        str(float(args.public_cell_agent_spacing_m)),
        *(
            [
                "--enable-public-cell-spacing-near-arrival-protection",
                "--public-cell-spacing-near-arrival-protection-xy-m",
                str(float(args.public_cell_spacing_near_arrival_protection_xy_m)),
                "--public-cell-spacing-near-arrival-protection-z-m",
                str(float(args.public_cell_spacing_near_arrival_protection_z_m)),
            ]
            if bool(args.enable_public_cell_spacing_near_arrival_protection)
            else []
        ),
        "--min-unique-route-sequences",
        str(int(args.min_unique_route_sequences)),
        "--frontier-utility-gain-weight",
        str(float(args.frontier_utility_gain_weight)),
        "--frontier-utility-distance-cost",
        str(float(args.frontier_utility_distance_cost)),
        "--frontier-utility-north-progress-weight",
        str(float(args.frontier_utility_north_progress_weight)),
        "--frontier-utility-mid-altitude-bonus",
        str(float(args.frontier_utility_mid_altitude_bonus)),
        "--frontier-utility-upper-altitude-bonus",
        str(float(args.frontier_utility_upper_altitude_bonus)),
        "--frontier-utility-roof-altitude-bonus",
        str(float(args.frontier_utility_roof_altitude_bonus)),
        "--frontier-utility-reserved-spacing-weight",
        str(float(args.frontier_utility_reserved_spacing_weight)),
    ]
    row_dir.mkdir(parents=True, exist_ok=True)
    argfile = row_dir / "live_runner_args.txt"
    argfile.write_text("\n".join(str(value) for value in live_args) + "\n", encoding="utf-8")
    return [
        "cmd.exe",
        "/c",
        str(ISAACLAB_BAT),
        "-p",
        str(LIVE_RUNNER),
        f"@{argfile}",
    ]


def _summarize_gate(row: dict[str, Any], row_dir: Path, returncode: int, command: list[str]) -> dict[str, Any]:
    gate_path = row_dir / "gate_decision.json"
    payload: dict[str, Any] = {
        **row,
        "returncode": int(returncode),
        "gate_decision": str(gate_path),
        "command_sha256": _sha256_text(" ".join(command)),
        "row_public_manifest": _command_arg(command, "--public-manifest"),
        "row_hidden_manifest": _command_arg(command, "--hidden-manifest"),
        "row_output_dir": _command_arg(command, "--output-dir"),
    }
    if not gate_path.is_file():
        payload.update(
            {
                "row_execution_ok": False,
                "row_task_success": False,
                "returncode_zero": int(returncode) == 0,
                "gate_status": "missing_gate_decision",
            }
        )
        return payload
    gate = _read_json(gate_path)
    dynamic_reseed_last_report = gate.get("dynamic_public_route_reseed_last_report") or {}
    if not isinstance(dynamic_reseed_last_report, dict):
        dynamic_reseed_last_report = {}

    def _dynamic_gate_value(key: str, default: Any = 0.0) -> Any:
        value = gate.get(key)
        if value is None:
            value = dynamic_reseed_last_report.get(key)
        if value is None and key == "dynamic_public_route_descriptor_residual_scale_requested":
            value = gate.get("dynamic_public_route_descriptor_residual_scale")
            if value is None:
                value = dynamic_reseed_last_report.get("dynamic_public_route_descriptor_residual_scale")
        if value is None and key == "dynamic_public_route_descriptor_residual_enabled":
            value = (
                str(row.get("method")) != "proposed_no_desc"
                and float(_dynamic_gate_value("dynamic_public_route_descriptor_residual_scale", 0.0) or 0.0)
                > 1.0e-8
                and float(_dynamic_gate_value("dynamic_public_route_descriptor_effective_l1", 0.0) or 0.0)
                > 1.0e-8
            )
        return default if value is None else value

    ranker_records_raw = gate.get("t32_descriptor_cell_ranker_records") or []
    ranker_records = ranker_records_raw if isinstance(ranker_records_raw, list) else []
    ranker_ranks = [
        float(item["ranker_cell_rank"])
        for item in ranker_records
        if isinstance(item, dict) and item.get("ranker_cell_rank") is not None
    ]
    ranker_probabilities = [
        float(item["ranker_probability"])
        for item in ranker_records
        if isinstance(item, dict) and item.get("ranker_probability") is not None
    ]
    ranker_base_xy_shifts = [
        float(item["base_xy_shift_m"])
        for item in ranker_records
        if isinstance(item, dict) and item.get("base_xy_shift_m") is not None
    ]
    ranker_base_z_shifts = [
        float(item["base_z_shift_m"])
        for item in ranker_records
        if isinstance(item, dict) and item.get("base_z_shift_m") is not None
    ]
    ranker_base_score_margins = [
        float(item["score_margin_vs_base"])
        for item in ranker_records
        if isinstance(item, dict) and item.get("score_margin_vs_base") is not None
    ]
    override_ranker_records_raw = gate.get("t32_descriptor_override_ranker_records") or []
    override_ranker_records = override_ranker_records_raw if isinstance(override_ranker_records_raw, list) else []
    override_ranker_ranks = [
        float(item["override_ranker_cell_rank"])
        for item in override_ranker_records
        if isinstance(item, dict) and item.get("override_ranker_cell_rank") is not None
    ]
    override_ranker_probabilities = [
        float(item["override_ranker_probability"])
        for item in override_ranker_records
        if isinstance(item, dict) and item.get("override_ranker_probability") is not None
    ]
    override_ranker_base_probabilities = [
        float(item["base_override_ranker_probability"])
        for item in override_ranker_records
        if isinstance(item, dict) and item.get("base_override_ranker_probability") is not None
    ]
    override_ranker_base_xy_shifts = [
        float(item["base_xy_shift_m"])
        for item in override_ranker_records
        if isinstance(item, dict) and item.get("base_xy_shift_m") is not None
    ]
    override_ranker_base_z_shifts = [
        float(item["base_z_shift_m"])
        for item in override_ranker_records
        if isinstance(item, dict) and item.get("base_z_shift_m") is not None
    ]
    override_ranker_rejection_counts_raw = gate.get("t32_descriptor_override_ranker_rejection_counts") or {}
    override_ranker_rejection_counts = (
        override_ranker_rejection_counts_raw if isinstance(override_ranker_rejection_counts_raw, dict) else {}
    )
    override_ranker_rejection_count_sum = sum(
        int(value)
        for value in override_ranker_rejection_counts.values()
        if isinstance(value, (int, float))
    )

    contact = gate.get("contact_force_max_n")
    contact_ok = contact is None or float(contact) <= 0.20
    diversity = gate.get("trajectory_diversity_report") or {}
    gate_checks = gate.get("gate_checks") or {}
    root_pairwise = gate.get("root_pairwise_min_3d_m") or {}
    targets_confirmed = int(gate.get("targets_confirmed", len(gate.get("confirmed_target_indices") or [])))
    targets_found = int(gate.get("targets_found", len(gate.get("discovered_target_indices") or [])))
    hidden_target_count = int(
        gate.get("hidden_target_count")
        or gate.get("public_manifest_target_count")
        or row.get("target_count")
        or 4
    )
    def _target_index_list(values: Any) -> list[int]:
        if not isinstance(values, list):
            return []
        indices: list[int] = []
        for value in values:
            try:
                indices.append(int(value))
            except (TypeError, ValueError):
                continue
        return sorted(set(indices))

    discovered_indices = _target_index_list(gate.get("discovered_target_indices"))
    confirmed_indices = _target_index_list(gate.get("confirmed_target_indices"))
    discovered_set = set(discovered_indices)
    confirmed_set = set(confirmed_indices)
    undiscovered_indices = _target_index_list(gate.get("undiscovered_target_indices"))
    if not undiscovered_indices:
        undiscovered_indices = [
            index for index in range(hidden_target_count) if index not in discovered_set
        ]
    unconfirmed_indices = _target_index_list(gate.get("unconfirmed_target_indices"))
    if not unconfirmed_indices:
        unconfirmed_indices = [
            index for index in range(hidden_target_count) if index not in confirmed_set
        ]
    target_state_events = gate.get("target_state_events") or []
    target_found_broadcast_events = [
        event for event in target_state_events if event.get("event") == "team_broadcast_target_found"
    ]
    target_confirm_assignment_events = [
        event for event in target_state_events if event.get("event") == "target_detected_assign_confirmers"
    ]
    target_confirmation_agents = int(gate.get("target_confirmation_agents") or 0)
    one_confirmer_per_assignment = all(
        len(event.get("assigned_confirm_agent_ids") or []) == 1 for event in target_confirm_assignment_events
    )
    broadcast_no_pre_detection_leak = all(
        not bool(event.get("pre_detection_hidden_coordinate_leak")) for event in target_found_broadcast_events
    )
    broadcast_continuing_search_ok = all(
        bool(event.get("search_agents_continue_other_targets")) for event in target_found_broadcast_events
    )
    team_blackboard_ok = (
        target_confirmation_agents == 1
        and len(target_found_broadcast_events) == targets_found
        and one_confirmer_per_assignment
        and broadcast_no_pre_detection_leak
        and broadcast_continuing_search_ok
        and bool(
            gate_checks.get(
                "broadcast_keeps_non_confirming_drones_searching",
                gate.get("broadcast_keeps_non_confirming_drones_searching", True),
            )
        )
    )
    unique_route_count = int(diversity.get("unique_public_cell_sequence_count") or 0)
    required_unique_routes = int(diversity.get("gate_requires_unique_sequences_ge") or 8)
    route_diversity_ok = unique_route_count >= required_unique_routes and bool(
        gate_checks.get("trajectory_diversity_ge_gate", unique_route_count >= required_unique_routes)
    )
    hidden_target_access_allowed_for_oracle = row.get("method") == ORACLE_METHOD
    fair_no_hidden_target_access = (
        not bool(gate.get("planner_uses_hidden_target_coordinates"))
        and not bool(gate.get("policy_receives_hidden_target_coordinates"))
        and not bool(gate.get("policy_receives_pre_detection_hidden_target_coordinates"))
    )
    success_all_targets_confirmed = targets_confirmed == hidden_target_count and (
        not confirmed_indices or len(set(confirmed_indices)) == hidden_target_count
    )
    success_4of4_confirmed = hidden_target_count == 4 and success_all_targets_confirmed
    row_execution_ok = (
        int(returncode) == 0
        and bool(gate.get("matrix_row_execution_ok"))
        and int(gate.get("agent_count", 0)) == 8
        and contact_ok
        and int(gate.get("out_of_bounds_count") or 0) == 0
    )
    row_task_success = (
        row_execution_ok
        and success_all_targets_confirmed
        and (route_diversity_ok or row.get("method") == HOVER_METHOD)
        and fair_no_hidden_target_access
        and team_blackboard_ok
    )
    realized_descriptor = gate.get("realized_descriptor")
    desired_descriptor = gate.get("desired_descriptor")
    actor_input_descriptor = gate.get("actor_input_descriptor")
    requested_descriptor_landing_mse = gate.get(
        "requested_descriptor_landing_mse",
        gate.get("descriptor_landing_mse"),
    )
    if requested_descriptor_landing_mse is None:
        requested_descriptor_landing_mse = _descriptor_mse(realized_descriptor, desired_descriptor)
    actor_input_descriptor_landing_mse = gate.get("actor_input_descriptor_landing_mse")
    if actor_input_descriptor_landing_mse is None:
        actor_input_descriptor_landing_mse = _descriptor_mse(realized_descriptor, actor_input_descriptor)
    online_map_report = gate.get("online_map_report")
    if not isinstance(online_map_report, dict):
        online_map_report = {}
    trajectory_collision_logged = "trajectory_segment_collision_count" in gate
    contact_force_logged = "max_contact_force_n" in gate or "contact_force_max_n" in gate
    out_of_bounds_logged = "out_of_bounds_count" in gate
    payload.update(
        {
            "row_execution_ok": bool(row_execution_ok),
            "row_task_success": bool(row_task_success),
            "returncode_zero": int(returncode) == 0,
            "gate_status": gate.get("gate_status"),
            "matrix_row_execution_ok": bool(gate.get("matrix_row_execution_ok")),
            "agent_count": gate.get("agent_count"),
            "hidden_target_count": hidden_target_count,
            "targets_found": targets_found,
            "targets_confirmed": targets_confirmed,
            "discovered_target_indices": discovered_indices,
            "confirmed_target_indices": confirmed_indices,
            "undiscovered_target_indices": undiscovered_indices,
            "unconfirmed_target_indices": unconfirmed_indices,
            "target_state_event_count": len(target_state_events),
            "target_completion_ratio": float(targets_confirmed) / max(1.0, float(hidden_target_count)),
            "success_all_targets_confirmed": bool(success_all_targets_confirmed),
            "success_4of4_confirmed": bool(success_4of4_confirmed),
            "all_targets_confirmed": bool(gate.get("all_targets_confirmed", success_all_targets_confirmed)),
            "time_to_first_target_s": gate.get("time_to_first_target_s"),
            "time_to_all_targets_s": gate.get("time_to_all_targets_s"),
            "explored_area_ratio": gate.get("explored_area_ratio"),
            "online_map_observed_count": online_map_report.get("observed_count"),
            "online_map_free_count": online_map_report.get("free_count"),
            "online_map_occupied_count": online_map_report.get("occupied_count"),
            "online_map_unknown_count": online_map_report.get("unknown_count"),
            "online_map_capacity": online_map_report.get("capacity"),
            "online_map_grid_shape": online_map_report.get("grid_shape"),
            "online_map_source": online_map_report.get("map_source"),
            "online_map_policy_receives_full_map": bool(
                online_map_report.get("policy_receives_full_map", False)
            ),
            "frontier_utility_weights": gate.get("frontier_utility_weights"),
            "coverage_curriculum_alpha": gate.get("coverage_curriculum_alpha"),
            "effective_coverage_curriculum_alpha": gate.get(
                "effective_coverage_curriculum_alpha",
                gate.get("coverage_curriculum_alpha"),
            ),
            "actor_command_residual_gain_m": gate.get("actor_command_residual_gain_m"),
            "effective_actor_command_residual_gain_m": gate.get(
                "effective_actor_command_residual_gain_m",
                gate.get("actor_command_residual_gain_m"),
            ),
            "actor_center_blend_disabled_by_zero_residual": bool(
                gate.get("actor_center_blend_disabled_by_zero_residual", False)
            ),
            "actor_center_blend_disable_reason": gate.get("actor_center_blend_disable_reason"),
            "max_contact_force_n": contact,
            "contact_force_logged": bool(contact_force_logged),
            "out_of_bounds_count": gate.get("out_of_bounds_count"),
            "out_of_bounds_logged": bool(out_of_bounds_logged),
            "trajectory_segment_collision_logged": bool(trajectory_collision_logged),
            "trajectory_segment_collision_count": (
                int(gate.get("trajectory_segment_collision_count") or 0)
                if trajectory_collision_logged
                else None
            ),
            "trajectory_segment_clearance_m": gate.get("trajectory_segment_clearance_m"),
            "public_path_clearance_m": gate.get("public_path_clearance_m"),
            "route_graph_clearance_m": gate.get("route_graph_clearance_m"),
            "line_of_sight_geometry_source": gate.get("line_of_sight_geometry_source"),
            "line_of_sight_box_count": gate.get("line_of_sight_box_count"),
            "full_city_motion_box_count": gate.get("full_city_motion_box_count"),
            "public_route_clearance_geometry_source": gate.get("public_route_clearance_geometry_source"),
            "public_route_box_count": gate.get("public_route_box_count"),
            "route_graph_inflation_radius_m": gate.get("route_graph_inflation_radius_m"),
            "route_graph_inflation_cost_scale": gate.get("route_graph_inflation_cost_scale"),
            "route_graph_inflation_decay": gate.get("route_graph_inflation_decay"),
            "route_graph_inflation_sample_count": gate.get("route_graph_inflation_sample_count"),
            "trajectory_guard_enabled": bool(gate.get("trajectory_guard_enabled")),
            "trajectory_guard_intervention_count": int(gate.get("trajectory_guard_intervention_count") or 0),
            "min_inter_drone_distance_m": root_pairwise.get("min"),
            "unique_public_cell_sequence_count": unique_route_count,
            "required_unique_route_sequence_count": required_unique_routes,
            "route_diversity_ok": bool(route_diversity_ok),
            "fair_no_hidden_target_access": bool(fair_no_hidden_target_access),
            "hidden_target_access_allowed_for_oracle_upper_bound": bool(hidden_target_access_allowed_for_oracle),
            "policy_receives_hidden_target_coordinates": bool(gate.get("policy_receives_hidden_target_coordinates")),
            "policy_receives_pre_detection_hidden_target_coordinates": bool(
                gate.get("policy_receives_pre_detection_hidden_target_coordinates")
            ),
            "target_confirmation_agents": target_confirmation_agents,
            "target_found_broadcast_count": len(target_found_broadcast_events),
            "target_confirm_assignment_count": len(target_confirm_assignment_events),
            "team_blackboard_ok": bool(team_blackboard_ok),
            "one_confirmer_per_target_assignment": bool(one_confirmer_per_assignment),
            "broadcast_no_pre_detection_hidden_coordinate_leak": bool(broadcast_no_pre_detection_leak),
            "broadcast_keeps_non_confirming_drones_searching": bool(broadcast_continuing_search_ok),
            "descriptor_landing_mse": requested_descriptor_landing_mse,
            "requested_descriptor_landing_mse": requested_descriptor_landing_mse,
            "actor_input_descriptor_landing_mse": actor_input_descriptor_landing_mse,
            "realized_descriptor": realized_descriptor,
            "desired_descriptor": desired_descriptor,
            "actor_input_descriptor": actor_input_descriptor,
            "live_descriptor_mode_requested": gate.get("live_descriptor_mode_requested"),
            "live_descriptor_mode_effective": gate.get("live_descriptor_mode_effective"),
            "live_descriptor_selected_pool_index": gate.get("live_descriptor_selected_pool_index"),
            "live_descriptor_pool_unique_count": gate.get("live_descriptor_pool_unique_count"),
            "live_descriptor_selected_hash": gate.get("live_descriptor_selected_hash"),
            "live_descriptor_pool_hash": gate.get("live_descriptor_pool_hash"),
            "live_descriptor_target_coordinates_used": bool(
                gate.get("live_descriptor_target_coordinates_used", False)
            ),
            "team_route_sequence_hash": gate.get("team_route_sequence_hash")
            or diversity.get("team_route_sequence_hash"),
            "actor_raw_route_hash": gate.get("actor_raw_route_hash") or diversity.get("actor_raw_route_hash"),
            "public_route_planner_hash": gate.get("public_route_planner_hash")
            or diversity.get("public_route_planner_hash"),
            "pre_safety_command_hash": gate.get("pre_safety_command_hash")
            or diversity.get("pre_safety_command_hash"),
            "post_safety_command_hash": gate.get("post_safety_command_hash")
            or diversity.get("post_safety_command_hash"),
            "executed_trajectory_hash": gate.get("executed_trajectory_hash")
            or diversity.get("executed_trajectory_hash"),
            "descriptor_route_coupling_mechanical_hash": gate.get("descriptor_route_coupling_mechanical_hash")
            or diversity.get("descriptor_route_coupling_mechanical_hash"),
            "descriptor_route_coupling_enabled": bool(gate.get("descriptor_route_coupling_enabled")),
            "descriptor_route_coupling_active": bool(gate.get("descriptor_route_coupling_active")),
            "descriptor_route_coupling_target_coordinates_used": bool(
                gate.get("descriptor_route_coupling_target_coordinates_used")
            ),
            "descriptor_utility_route_bias_enabled": bool(gate.get("descriptor_utility_route_bias_enabled")),
            "descriptor_utility_route_bias_active": bool(gate.get("descriptor_utility_route_bias_active")),
            "descriptor_utility_route_target_coordinates_used": bool(
                gate.get("descriptor_utility_route_target_coordinates_used")
            ),
            "descriptor_sector_route_balance_enabled": bool(gate.get("descriptor_sector_route_balance_enabled")),
            "descriptor_sector_route_balance_active": bool(gate.get("descriptor_sector_route_balance_active")),
            "descriptor_sector_route_target_coordinates_used": bool(
                gate.get("descriptor_sector_route_target_coordinates_used")
            ),
            "actor_frontier_route_starts_enabled": bool(gate.get("actor_frontier_route_starts_enabled")),
            "actor_frontier_route_starts_active": bool(gate.get("actor_frontier_route_starts_active")),
            "actor_frontier_route_starts_target_coordinates_used": bool(
                gate.get("actor_frontier_route_starts_target_coordinates_used")
            ),
            "t32_descriptor_cell_ranker_route_starts_enabled": bool(
                gate.get("t32_descriptor_cell_ranker_route_starts_enabled")
            ),
            "t32_descriptor_cell_ranker_route_starts_active": bool(
                gate.get("t32_descriptor_cell_ranker_route_starts_active")
            ),
            "t32_descriptor_cell_ranker_assignment_count": int(
                gate.get("t32_descriptor_cell_ranker_assignment_count") or 0
            ),
            "t32_descriptor_cell_ranker_agent_budget": int(
                gate.get("t32_descriptor_cell_ranker_agent_budget") or 0
            ),
            "t32_descriptor_cell_ranker_neutral_floor_agent_count": int(
                gate.get("t32_descriptor_cell_ranker_neutral_floor_agent_count") or 0
            ),
            "t32_descriptor_cell_ranker_min_xy_spread_m": float(
                gate.get("t32_descriptor_cell_ranker_min_xy_spread_m") or 0.0
            ),
            "t32_descriptor_cell_ranker_max_same_z_layer_agents": int(
                gate.get("t32_descriptor_cell_ranker_max_same_z_layer_agents") or 0
            ),
            "t32_descriptor_cell_ranker_max_base_xy_shift_m": float(
                gate.get("t32_descriptor_cell_ranker_max_base_xy_shift_m") or 0.0
            ),
            "t32_descriptor_cell_ranker_max_base_z_shift_m": float(
                gate.get("t32_descriptor_cell_ranker_max_base_z_shift_m") or 0.0
            ),
            "t32_descriptor_cell_ranker_min_probability": float(
                gate.get("t32_descriptor_cell_ranker_min_probability") or 0.0
            ),
            "t32_descriptor_cell_ranker_min_relative_probability": float(
                gate.get("t32_descriptor_cell_ranker_min_relative_probability") or 0.0
            ),
            "t32_descriptor_cell_ranker_max_cell_rank": int(
                gate.get("t32_descriptor_cell_ranker_max_cell_rank") or 0
            ),
            "t32_descriptor_cell_ranker_min_base_score_margin": float(
                gate.get("t32_descriptor_cell_ranker_min_base_score_margin") or 0.0
            ),
            "t32_descriptor_cell_ranker_base_score_margin_reject_count": int(
                gate.get("t32_descriptor_cell_ranker_base_score_margin_reject_count") or 0
            ),
            "t32_descriptor_cell_ranker_selected_rank_min": (
                min(ranker_ranks) if ranker_ranks else None
            ),
            "t32_descriptor_cell_ranker_selected_rank_max": (
                max(ranker_ranks) if ranker_ranks else None
            ),
            "t32_descriptor_cell_ranker_selected_probability_min": (
                min(ranker_probabilities) if ranker_probabilities else None
            ),
            "t32_descriptor_cell_ranker_selected_probability_max": (
                max(ranker_probabilities) if ranker_probabilities else None
            ),
            "t32_descriptor_cell_ranker_selected_base_xy_shift_max_m": (
                max(ranker_base_xy_shifts) if ranker_base_xy_shifts else None
            ),
            "t32_descriptor_cell_ranker_selected_base_z_shift_max_m": (
                max(ranker_base_z_shifts) if ranker_base_z_shifts else None
            ),
            "t32_descriptor_cell_ranker_selected_score_margin_min": (
                min(ranker_base_score_margins) if ranker_base_score_margins else None
            ),
            "t32_descriptor_cell_ranker_selected_score_margin_max": (
                max(ranker_base_score_margins) if ranker_base_score_margins else None
            ),
            "t32_descriptor_cell_ranker_public_cell_count": int(
                gate.get("t32_descriptor_cell_ranker_public_cell_count") or 0
            ),
            "t32_descriptor_cell_ranker_assignment_hash": gate.get(
                "t32_descriptor_cell_ranker_assignment_hash"
            ),
            "t32_descriptor_cell_ranker_checkpoint": gate.get("t32_descriptor_cell_ranker_checkpoint"),
            "t32_descriptor_cell_ranker_target_coordinates_used": bool(
                gate.get("t32_descriptor_cell_ranker_target_coordinates_used")
            ),
            "t32_descriptor_override_ranker_route_starts_enabled": bool(
                gate.get("t32_descriptor_override_ranker_route_starts_enabled")
            ),
            "t32_descriptor_override_ranker_route_starts_active": bool(
                gate.get("t32_descriptor_override_ranker_route_starts_active")
            ),
            "t32_descriptor_override_ranker_assignment_count": int(
                gate.get("t32_descriptor_override_ranker_assignment_count") or 0
            ),
            "t32_descriptor_override_ranker_agent_budget": int(
                gate.get("t32_descriptor_override_ranker_agent_budget") or 0
            ),
            "t32_descriptor_override_ranker_neutral_floor_agent_count": int(
                gate.get("t32_descriptor_override_ranker_neutral_floor_agent_count") or 0
            ),
            "t32_descriptor_override_ranker_min_xy_spread_m": float(
                gate.get("t32_descriptor_override_ranker_min_xy_spread_m") or 0.0
            ),
            "t32_descriptor_override_ranker_max_same_z_layer_agents": int(
                gate.get("t32_descriptor_override_ranker_max_same_z_layer_agents") or 0
            ),
            "t32_descriptor_override_ranker_max_base_xy_shift_m": float(
                gate.get("t32_descriptor_override_ranker_max_base_xy_shift_m") or 0.0
            ),
            "t32_descriptor_override_ranker_max_base_z_shift_m": float(
                gate.get("t32_descriptor_override_ranker_max_base_z_shift_m") or 0.0
            ),
            "t32_descriptor_override_ranker_min_probability": float(
                gate.get("t32_descriptor_override_ranker_min_probability") or 0.0
            ),
            "t32_descriptor_override_ranker_min_relative_probability": float(
                gate.get("t32_descriptor_override_ranker_min_relative_probability") or 0.0
            ),
            "t32_descriptor_override_ranker_max_cell_rank": int(
                gate.get("t32_descriptor_override_ranker_max_cell_rank") or 0
            ),
            "t32_descriptor_override_ranker_rejection_count_sum": int(override_ranker_rejection_count_sum),
            "t32_descriptor_override_ranker_selected_rank_min": (
                min(override_ranker_ranks) if override_ranker_ranks else None
            ),
            "t32_descriptor_override_ranker_selected_rank_max": (
                max(override_ranker_ranks) if override_ranker_ranks else None
            ),
            "t32_descriptor_override_ranker_selected_probability_min": (
                min(override_ranker_probabilities) if override_ranker_probabilities else None
            ),
            "t32_descriptor_override_ranker_selected_probability_max": (
                max(override_ranker_probabilities) if override_ranker_probabilities else None
            ),
            "t32_descriptor_override_ranker_selected_base_probability_min": (
                min(override_ranker_base_probabilities) if override_ranker_base_probabilities else None
            ),
            "t32_descriptor_override_ranker_selected_base_probability_max": (
                max(override_ranker_base_probabilities) if override_ranker_base_probabilities else None
            ),
            "t32_descriptor_override_ranker_selected_base_xy_shift_max_m": (
                max(override_ranker_base_xy_shifts) if override_ranker_base_xy_shifts else None
            ),
            "t32_descriptor_override_ranker_selected_base_z_shift_max_m": (
                max(override_ranker_base_z_shifts) if override_ranker_base_z_shifts else None
            ),
            "t32_descriptor_override_ranker_public_cell_count": int(
                gate.get("t32_descriptor_override_ranker_public_cell_count") or 0
            ),
            "t32_descriptor_override_ranker_assignment_hash": gate.get(
                "t32_descriptor_override_ranker_assignment_hash"
            ),
            "t32_descriptor_override_ranker_checkpoint": gate.get("t32_descriptor_override_ranker_checkpoint"),
            "t32_descriptor_override_ranker_target_coordinates_used": bool(
                gate.get("t32_descriptor_override_ranker_target_coordinates_used")
            ),
            "route_level_teacher_enabled": bool(gate.get("route_level_teacher_enabled")),
            "route_level_teacher_active": bool(gate.get("route_level_teacher_active")),
            "route_level_teacher_hash": gate.get("route_level_teacher_hash"),
            "route_level_teacher_target_coordinates_used": bool(
                gate.get("route_level_teacher_target_coordinates_used")
            ),
            "route_level_teacher_hidden_manifest_used": bool(
                gate.get("route_level_teacher_hidden_manifest_used")
            ),
            "public_frontier_z_values_m": gate.get("public_frontier_z_values_m"),
            "public_frontier_low_altitude_layer_enabled": bool(
                gate.get("public_frontier_low_altitude_layer_enabled", False)
            ),
            "dynamic_public_route_reseed_enabled": bool(gate.get("dynamic_public_route_reseed_enabled")),
            "dynamic_public_route_reseed_for_descriptor_ablations_enabled": bool(
                gate.get("dynamic_public_route_reseed_for_descriptor_ablations_enabled")
            ),
            "dynamic_public_route_reseed_active": bool(gate.get("dynamic_public_route_reseed_active")),
            "dynamic_public_route_reseed_target_coordinates_used": bool(
                gate.get("dynamic_public_route_reseed_target_coordinates_used")
            ),
            "dynamic_public_route_reseed_event_count": int(
                gate.get("dynamic_public_route_reseed_event_count") or 0
            ),
            "dynamic_public_route_descriptor_residual_scale": float(
                _dynamic_gate_value("dynamic_public_route_descriptor_residual_scale", 0.0) or 0.0
            ),
            "dynamic_public_route_descriptor_residual_scale_requested": float(
                _dynamic_gate_value("dynamic_public_route_descriptor_residual_scale_requested", 0.0) or 0.0
            ),
            "dynamic_public_route_descriptor_residual_enabled": bool(
                _dynamic_gate_value("dynamic_public_route_descriptor_residual_enabled", False)
            ),
            "dynamic_public_route_descriptor_effective_l1": float(
                _dynamic_gate_value("dynamic_public_route_descriptor_effective_l1", 0.0) or 0.0
            ),
            "dynamic_public_route_descriptor_raw_revisit_pressure": float(
                _dynamic_gate_value("dynamic_public_route_descriptor_raw_revisit_pressure", 0.0) or 0.0
            ),
            "dynamic_public_route_descriptor_anti_revisit_pressure": float(
                _dynamic_gate_value("dynamic_public_route_descriptor_anti_revisit_pressure", 0.0) or 0.0
            ),
            "dynamic_public_route_frontier_debt_enabled": bool(
                _dynamic_gate_value("dynamic_public_route_frontier_debt_enabled", False)
            ),
            "dynamic_public_route_frontier_debt_weight": float(
                _dynamic_gate_value("dynamic_public_route_frontier_debt_weight", 0.0) or 0.0
            ),
            "dynamic_public_route_frontier_debt_xy_bins": int(
                _dynamic_gate_value("dynamic_public_route_frontier_debt_xy_bins", 0) or 0
            ),
            "dynamic_public_route_coverage_retention_telemetry_enabled": bool(
                _dynamic_gate_value(
                    "dynamic_public_route_coverage_retention_telemetry_enabled",
                    False,
                )
            ),
            "dynamic_public_route_coverage_retention_computation_enabled": bool(
                _dynamic_gate_value(
                    "dynamic_public_route_coverage_retention_computation_enabled",
                    False,
                )
            ),
            "dynamic_public_route_coverage_retention_authority_enabled": bool(
                _dynamic_gate_value(
                    "dynamic_public_route_coverage_retention_authority_enabled",
                    False,
                )
            ),
            "dynamic_public_route_coverage_retention_tail_queue_enabled": bool(
                _dynamic_gate_value(
                    "dynamic_public_route_coverage_retention_tail_queue_enabled",
                    False,
                )
            ),
            "dynamic_public_route_coverage_retention_authority_gate_pass": bool(
                _dynamic_gate_value(
                    "dynamic_public_route_coverage_retention_authority_gate_pass",
                    False,
                )
            ),
            "dynamic_public_route_coverage_retention_authority_count": int(
                gate.get("dynamic_public_route_coverage_retention_authority_count", 0)
                or 0
            ),
            "dynamic_public_route_coverage_retention_tail_queue_candidate_count": int(
                gate.get(
                    "dynamic_public_route_coverage_retention_tail_queue_candidate_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_coverage_retention_tail_queue_applied_count": int(
                gate.get(
                    "dynamic_public_route_coverage_retention_tail_queue_applied_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_coverage_retention_tail_queue_route_length_blocked_count": int(
                gate.get(
                    "dynamic_public_route_coverage_retention_tail_queue_route_length_blocked_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_coverage_retention_tail_queue_preserved_after_timeout_count": int(
                gate.get(
                    "dynamic_public_route_coverage_retention_tail_queue_preserved_after_timeout_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_coverage_retention_tail_queue_advance_count": int(
                gate.get(
                    "dynamic_public_route_coverage_retention_tail_queue_advance_count",
                    0,
                )
                or 0
            ),
            "public_route_prefix_continuity_protection_enabled": bool(
                gate.get("public_route_prefix_continuity_protection_enabled", False)
                or _dynamic_gate_value(
                    "dynamic_public_route_prefix_continuity_protection_enabled",
                    False,
                )
            ),
            "public_route_prefix_continuity_max_tail_cells": int(
                gate.get(
                    "public_route_prefix_continuity_max_tail_cells",
                    _dynamic_gate_value(
                        "dynamic_public_route_prefix_continuity_max_tail_cells",
                        0,
                    ),
                )
                or 0
            ),
            "public_route_prefix_continuity_protection_event_count": int(
                gate.get("public_route_prefix_continuity_protection_event_count", 0)
                or 0
            ),
            "public_route_prefix_continuity_protected_event_count": int(
                gate.get("public_route_prefix_continuity_protected_event_count", 0)
                or 0
            ),
            "public_route_prefix_continuity_direct_erased_count": int(
                gate.get("public_route_prefix_continuity_direct_erased_count", 0)
                or 0
            ),
            "public_route_prefix_continuity_preserved_after_timeout_count": int(
                gate.get(
                    "public_route_prefix_continuity_preserved_after_timeout_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_tail_queue_enabled": bool(
                gate.get("dynamic_public_route_semantic_east_high_tail_queue_enabled")
            ),
            "dynamic_public_route_semantic_east_high_tail_queue_candidate_count": int(
                gate.get(
                    "dynamic_public_route_semantic_east_high_tail_queue_candidate_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_tail_queue_applied_count": int(
                gate.get(
                    "dynamic_public_route_semantic_east_high_tail_queue_applied_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_tail_queue_selection_source_blocked_count": int(
                gate.get(
                    "dynamic_public_route_semantic_east_high_tail_queue_selection_source_blocked_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_tail_queue_route_length_blocked_count": int(
                gate.get(
                    "dynamic_public_route_semantic_east_high_tail_queue_route_length_blocked_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_tail_queue_preserved_after_timeout_count": int(
                gate.get(
                    "dynamic_public_route_semantic_east_high_tail_queue_preserved_after_timeout_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_tail_queue_advance_count": int(
                gate.get(
                    "dynamic_public_route_semantic_east_high_tail_queue_advance_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_tail_queue_max_per_row": int(
                gate.get("dynamic_public_route_semantic_east_high_tail_queue_max_per_row")
                or 0
            ),
            "dynamic_public_route_semantic_east_high_tail_queue_distance_timeout_max_updates": int(
                gate.get(
                    "dynamic_public_route_semantic_east_high_tail_queue_distance_timeout_max_updates",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_local_cluster_enabled": bool(
                gate.get("dynamic_public_route_semantic_east_high_local_cluster_enabled")
            ),
            "dynamic_public_route_semantic_east_high_local_cluster_source_tail_enabled": bool(
                gate.get(
                    "dynamic_public_route_semantic_east_high_local_cluster_source_tail_enabled"
                )
            ),
            "dynamic_public_route_semantic_east_high_suppressed_source_prefix_enabled": bool(
                gate.get(
                    "dynamic_public_route_semantic_east_high_suppressed_source_prefix_enabled"
                )
            ),
            "dynamic_public_route_semantic_east_high_suppressed_source_prefix_max_cells": int(
                gate.get(
                    "dynamic_public_route_semantic_east_high_suppressed_source_prefix_max_cells",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_suppressed_source_prefix_max_route_length_m": float(
                gate.get(
                    "dynamic_public_route_semantic_east_high_suppressed_source_prefix_max_route_length_m",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_semantic_east_high_local_cluster_count": int(
                gate.get(
                    "dynamic_public_route_semantic_east_high_local_cluster_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_local_cluster_appended_cell_count": int(
                gate.get(
                    "dynamic_public_route_semantic_east_high_local_cluster_appended_cell_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_local_cluster_route_blocked_count": int(
                gate.get(
                    "dynamic_public_route_semantic_east_high_local_cluster_route_blocked_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_local_cluster_fanout_count": int(
                gate.get(
                    "dynamic_public_route_semantic_east_high_local_cluster_fanout_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_local_cluster_fanout_agent_count": int(
                gate.get(
                    "dynamic_public_route_semantic_east_high_local_cluster_fanout_agent_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_local_cluster_source_tail_suppressed_count": int(
                gate.get(
                    "dynamic_public_route_semantic_east_high_local_cluster_source_tail_suppressed_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_local_cluster_source_tail_task_phase_blocked_count": int(
                gate.get(
                    "dynamic_public_route_semantic_east_high_local_cluster_source_tail_task_phase_blocked_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_suppressed_source_prefix_candidate_count": int(
                gate.get(
                    "dynamic_public_route_semantic_east_high_suppressed_source_prefix_candidate_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_suppressed_source_prefix_applied_count": int(
                gate.get(
                    "dynamic_public_route_semantic_east_high_suppressed_source_prefix_applied_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_suppressed_source_prefix_route_length_blocked_count": int(
                gate.get(
                    "dynamic_public_route_semantic_east_high_suppressed_source_prefix_route_length_blocked_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_coverage_retention_noop_authority_candidate_count": int(
                gate.get(
                    "dynamic_public_route_coverage_retention_noop_authority_candidate_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_coverage_retention_would_select_if_authority_enabled_count": int(
                gate.get(
                    "dynamic_public_route_coverage_retention_would_select_if_authority_enabled_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_coverage_retention_changes_default_candidate_count": int(
                gate.get(
                    "dynamic_public_route_coverage_retention_changes_default_candidate_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_coverage_retention_regret_blocked_candidate_count": int(
                gate.get(
                    "dynamic_public_route_coverage_retention_regret_blocked_candidate_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_coverage_retention_quiet_blocked_candidate_count": int(
                gate.get(
                    "dynamic_public_route_coverage_retention_quiet_blocked_candidate_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_coverage_retention_evaluation_preempted_by_prior_authority_count": int(
                gate.get(
                    "dynamic_public_route_coverage_retention_evaluation_preempted_by_prior_authority_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_coverage_retention_min_neutral_regret_to_change_default": (
                float(
                    gate.get(
                        "dynamic_public_route_coverage_retention_min_neutral_regret_to_change_default"
                    )
                )
                if gate.get(
                    "dynamic_public_route_coverage_retention_min_neutral_regret_to_change_default"
                )
                is not None
                else None
            ),
            "dynamic_public_route_coverage_retention_max_priority_change_default": float(
                gate.get(
                    "dynamic_public_route_coverage_retention_max_priority_change_default",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_coverage_retention_min_priority": float(
                _dynamic_gate_value(
                    "dynamic_public_route_coverage_retention_min_priority",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_coverage_retention_max_neutral_regret": float(
                _dynamic_gate_value(
                    "dynamic_public_route_coverage_retention_max_neutral_regret",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_coverage_retention_tail_queue_max_neutral_regret": float(
                _dynamic_gate_value(
                    "dynamic_public_route_coverage_retention_tail_queue_max_neutral_regret",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_coverage_retention_tail_queue_max_route_length_m": float(
                _dynamic_gate_value(
                    "dynamic_public_route_coverage_retention_tail_queue_max_route_length_m",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_coverage_retention_min_update": int(
                _dynamic_gate_value(
                    "dynamic_public_route_coverage_retention_min_update",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_coverage_retention_min_no_discovery_updates": int(
                _dynamic_gate_value(
                    "dynamic_public_route_coverage_retention_min_no_discovery_updates",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_coverage_retention_distance_cost": float(
                _dynamic_gate_value(
                    "dynamic_public_route_coverage_retention_distance_cost",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_coverage_retention_sector_weight": float(
                _dynamic_gate_value(
                    "dynamic_public_route_coverage_retention_sector_weight",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_coverage_retention_target_coordinates_used": bool(
                _dynamic_gate_value(
                    "dynamic_public_route_coverage_retention_target_coordinates_used",
                    False,
                )
            ),
            "dynamic_public_route_coverage_retention_best_candidate_priority": float(
                _dynamic_gate_value(
                    "dynamic_public_route_coverage_retention_best_candidate_priority",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_coverage_retention_best_candidate_public_cell_xyz": _dynamic_gate_value(
                "dynamic_public_route_coverage_retention_best_candidate_public_cell_xyz",
                None,
            ),
            "dynamic_public_route_semantic_volume_debt_enabled": bool(
                _dynamic_gate_value("dynamic_public_route_semantic_volume_debt_enabled", False)
            ),
            "dynamic_public_route_semantic_volume_debt_target_coordinates_used": bool(
                _dynamic_gate_value("dynamic_public_route_semantic_volume_debt_target_coordinates_used", False)
            ),
            "dynamic_public_route_semantic_volume_debt_weight": float(
                _dynamic_gate_value("dynamic_public_route_semantic_volume_debt_weight", 0.0) or 0.0
            ),
            "dynamic_public_route_neutral_volume_debt_weight": float(
                _dynamic_gate_value("dynamic_public_route_neutral_volume_debt_weight", 0.0) or 0.0
            ),
            "dynamic_public_route_semantic_volume_debt_xy_bins": int(
                _dynamic_gate_value("dynamic_public_route_semantic_volume_debt_xy_bins", 0) or 0
            ),
            "dynamic_public_route_semantic_volume_debt_z_bins": int(
                _dynamic_gate_value("dynamic_public_route_semantic_volume_debt_z_bins", 0) or 0
            ),
            "dynamic_public_route_semantic_volume_debt_gate_pass": bool(
                _dynamic_gate_value("dynamic_public_route_semantic_volume_debt_gate_pass", False)
            ),
            "dynamic_public_route_semantic_volume_debt_authority": float(
                _dynamic_gate_value("dynamic_public_route_semantic_volume_debt_authority", 0.0) or 0.0
            ),
            "dynamic_public_route_semantic_volume_debt_revisit_window_updates": int(
                _dynamic_gate_value("dynamic_public_route_semantic_volume_debt_revisit_window_updates", 0) or 0
            ),
            "dynamic_public_route_semantic_volume_debt_revisit_penalty": float(
                _dynamic_gate_value("dynamic_public_route_semantic_volume_debt_revisit_penalty", 0.0) or 0.0
            ),
            "dynamic_public_route_semantic_volume_debt_cumulative_revisit_weight": float(
                _dynamic_gate_value(
                    "dynamic_public_route_semantic_volume_debt_cumulative_revisit_weight",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_semantic_volume_debt_east_high_bonus_weight": float(
                _dynamic_gate_value(
                    "dynamic_public_route_semantic_volume_debt_east_high_bonus_weight",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_semantic_volume_debt_east_high_max_neutral_regret": float(
                _dynamic_gate_value(
                    "dynamic_public_route_semantic_volume_debt_east_high_max_neutral_regret",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_semantic_descriptor_public_info_max_neutral_regret": float(
                _dynamic_gate_value(
                    "dynamic_public_route_semantic_descriptor_public_info_max_neutral_regret",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_semantic_east_high_info_gain_guard_enabled": bool(
                _dynamic_gate_value(
                    "dynamic_public_route_semantic_east_high_info_gain_guard_enabled",
                    False,
                )
            ),
            "dynamic_public_route_semantic_volume_debt_low_altitude_bonus_weight": float(
                _dynamic_gate_value(
                    "dynamic_public_route_semantic_volume_debt_low_altitude_bonus_weight",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_semantic_volume_debt_low_altitude_max_neutral_regret": float(
                _dynamic_gate_value(
                    "dynamic_public_route_semantic_volume_debt_low_altitude_max_neutral_regret",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_high_over_low_revisit_telemetry_enabled": bool(
                _dynamic_gate_value("dynamic_public_route_high_over_low_revisit_telemetry_enabled", False)
            ),
            "dynamic_public_route_high_over_low_revisit_computation_enabled": bool(
                _dynamic_gate_value("dynamic_public_route_high_over_low_revisit_computation_enabled", False)
            ),
            "dynamic_public_route_high_over_low_revisit_authority_enabled": bool(
                _dynamic_gate_value("dynamic_public_route_high_over_low_revisit_authority_enabled", False)
            ),
            "dynamic_public_route_high_over_low_revisit_authority_gate_pass": bool(
                _dynamic_gate_value("dynamic_public_route_high_over_low_revisit_authority_gate_pass", False)
            ),
            "dynamic_public_route_high_over_low_revisit_authority_off_cycle_window": bool(
                _dynamic_gate_value(
                    "dynamic_public_route_high_over_low_revisit_authority_off_cycle_window",
                    False,
                )
            ),
            "dynamic_public_route_high_over_low_revisit_authority_min_priority": float(
                _dynamic_gate_value(
                    "dynamic_public_route_high_over_low_revisit_authority_min_priority",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_high_over_low_revisit_authority_max_neutral_regret": float(
                _dynamic_gate_value(
                    "dynamic_public_route_high_over_low_revisit_authority_max_neutral_regret",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_high_over_low_revisit_authority_min_update": int(
                _dynamic_gate_value(
                    "dynamic_public_route_high_over_low_revisit_authority_min_update",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_high_over_low_revisit_authority_min_age_updates": int(
                _dynamic_gate_value(
                    "dynamic_public_route_high_over_low_revisit_authority_min_age_updates",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_high_over_low_revisit_debt_cell_descent_max_z_step_m": float(
                _dynamic_gate_value(
                    "dynamic_public_route_high_over_low_revisit_debt_cell_descent_max_z_step_m",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_high_over_low_revisit_authority_count": int(
                gate.get("dynamic_public_route_high_over_low_revisit_authority_count", 0)
                or 0
            ),
            "dynamic_public_route_high_over_low_revisit_target_coordinates_used": bool(
                _dynamic_gate_value("dynamic_public_route_high_over_low_revisit_target_coordinates_used", False)
            ),
            "dynamic_public_route_high_over_low_revisit_overflight_xy_radius_m": float(
                _dynamic_gate_value(
                    "dynamic_public_route_high_over_low_revisit_overflight_xy_radius_m",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_high_over_low_revisit_min_z_gap_m": float(
                _dynamic_gate_value("dynamic_public_route_high_over_low_revisit_min_z_gap_m", 0.0) or 0.0
            ),
            "dynamic_public_route_high_over_low_revisit_standoff_min_xy_m": float(
                _dynamic_gate_value(
                    "dynamic_public_route_high_over_low_revisit_standoff_min_xy_m",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_high_over_low_revisit_standoff_max_xy_m": float(
                _dynamic_gate_value(
                    "dynamic_public_route_high_over_low_revisit_standoff_max_xy_m",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_high_over_low_revisit_standoff_max_z_gap_m": float(
                _dynamic_gate_value(
                    "dynamic_public_route_high_over_low_revisit_standoff_max_z_gap_m",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_high_over_low_revisit_debt_count": int(
                _dynamic_gate_value("dynamic_public_route_high_over_low_revisit_debt_count", 0) or 0
            ),
            "dynamic_public_route_high_over_low_revisit_debt_sector_count": int(
                _dynamic_gate_value("dynamic_public_route_high_over_low_revisit_debt_sector_count", 0) or 0
            ),
            "dynamic_public_route_high_over_low_revisit_best_debt_priority": float(
                _dynamic_gate_value("dynamic_public_route_high_over_low_revisit_best_debt_priority", 0.0)
                or 0.0
            ),
            "dynamic_public_route_high_over_low_revisit_best_debt_public_cell_xyz": _dynamic_gate_value(
                "dynamic_public_route_high_over_low_revisit_best_debt_public_cell_xyz",
                None,
            ),
            "dynamic_public_route_high_over_low_revisit_best_candidate_priority": float(
                _dynamic_gate_value("dynamic_public_route_high_over_low_revisit_best_candidate_priority", 0.0)
                or 0.0
            ),
            "dynamic_public_route_high_over_low_revisit_best_candidate_public_cell_xyz": _dynamic_gate_value(
                "dynamic_public_route_high_over_low_revisit_best_candidate_public_cell_xyz",
                None,
            ),
            "dynamic_public_route_low_layer_sampled_viewpoint_repair_enabled": bool(
                _dynamic_gate_value(
                    "dynamic_public_route_low_layer_sampled_viewpoint_repair_enabled",
                    False,
                )
            ),
            "dynamic_public_route_low_layer_sampled_viewpoint_repair_gate_pass": bool(
                _dynamic_gate_value(
                    "dynamic_public_route_low_layer_sampled_viewpoint_repair_gate_pass",
                    False,
                )
            ),
            "dynamic_public_route_low_layer_sampled_viewpoint_repair_min_update": int(
                _dynamic_gate_value(
                    "dynamic_public_route_low_layer_sampled_viewpoint_repair_min_update",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_low_layer_sampled_viewpoint_repair_min_confirmed_count": int(
                _dynamic_gate_value(
                    "dynamic_public_route_low_layer_sampled_viewpoint_repair_min_confirmed_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_low_layer_sampled_viewpoint_repair_min_info_gain": float(
                _dynamic_gate_value(
                    "dynamic_public_route_low_layer_sampled_viewpoint_repair_min_info_gain",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_low_layer_sampled_viewpoint_repair_max_neutral_regret": float(
                _dynamic_gate_value(
                    "dynamic_public_route_low_layer_sampled_viewpoint_repair_max_neutral_regret",
                    0.0,
                )
                or 0.0
            ),
            "dynamic_public_route_low_layer_sampled_viewpoint_repair_max_agents_per_update": int(
                _dynamic_gate_value(
                    "dynamic_public_route_low_layer_sampled_viewpoint_repair_max_agents_per_update",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_low_layer_sampled_viewpoint_repair_count": int(
                gate.get("dynamic_public_route_low_layer_sampled_viewpoint_repair_count", 0)
                or 0
            ),
            "dynamic_public_route_low_layer_sampled_viewpoint_repair_protection_count": int(
                gate.get(
                    "dynamic_public_route_low_layer_sampled_viewpoint_repair_protection_count",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_low_layer_sampled_viewpoint_repair_target_coordinates_used": bool(
                _dynamic_gate_value(
                    "dynamic_public_route_low_layer_sampled_viewpoint_repair_target_coordinates_used",
                    False,
                )
            ),
            "dynamic_public_route_semantic_east_high_floor_exception_enabled": bool(
                _dynamic_gate_value(
                    "dynamic_public_route_semantic_east_high_floor_exception_enabled",
                    False,
                )
            ),
            "dynamic_public_route_semantic_east_high_floor_exception_min_low_mid_agents": int(
                _dynamic_gate_value(
                    "dynamic_public_route_semantic_east_high_floor_exception_min_low_mid_agents",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_floor_exception_min_update": int(
                _dynamic_gate_value(
                    "dynamic_public_route_semantic_east_high_floor_exception_min_update",
                    0,
                )
                or 0
            ),
            "dynamic_public_route_semantic_east_high_floor_exception_count": int(
                gate.get("dynamic_public_route_semantic_east_high_floor_exception_count", 0)
                or 0
            ),
            "dynamic_public_route_sequential_occupancy_update_enabled": bool(
                _dynamic_gate_value("dynamic_public_route_sequential_occupancy_update_enabled", False)
            ),
            "dynamic_public_route_coverage_floor_guard_enabled": bool(
                _dynamic_gate_value("dynamic_public_route_coverage_floor_guard_enabled", False)
            ),
            "dynamic_public_route_coverage_floor_min_low_mid_agents": int(
                _dynamic_gate_value("dynamic_public_route_coverage_floor_min_low_mid_agents", 0) or 0
            ),
            "dynamic_public_route_no_regret_public_utility_gate_enabled": bool(
                _dynamic_gate_value("dynamic_public_route_no_regret_public_utility_gate_enabled", False)
            ),
            "dynamic_public_route_no_regret_public_utility_min_margin": float(
                _dynamic_gate_value("dynamic_public_route_no_regret_public_utility_min_margin", 0.0) or 0.0
            ),
            "dynamic_public_route_no_regret_public_utility_max_regret": float(
                _dynamic_gate_value("dynamic_public_route_no_regret_public_utility_max_regret", 0.0) or 0.0
            ),
            "dynamic_public_route_no_regret_public_utility_max_regret_ratio": float(
                _dynamic_gate_value("dynamic_public_route_no_regret_public_utility_max_regret_ratio", 0.0) or 0.0
            ),
            "dynamic_public_route_reseed_persistent_agent_floor": int(
                gate.get("dynamic_public_route_reseed_persistent_agent_floor") or 0
            ),
            "dynamic_public_route_reseed_persistent_agent_selection": str(
                gate.get("dynamic_public_route_reseed_persistent_agent_selection") or "source"
            ),
            "dynamic_public_route_persistence_floor_soft_lateral_reseed_enabled": bool(
                gate.get("dynamic_public_route_persistence_floor_soft_lateral_reseed_enabled")
            ),
            "dynamic_public_route_persistence_floor_soft_lateral_reseed_active_count": int(
                gate.get("dynamic_public_route_persistence_floor_soft_lateral_reseed_active_count") or 0
            ),
            "descriptor_workload_segment_retasking_enabled": bool(
                gate.get("descriptor_workload_segment_retasking_enabled", False)
            ),
            "descriptor_workload_segment_target_coordinates_used": bool(
                gate.get("descriptor_workload_segment_target_coordinates_used", False)
            ),
            "dynamic_public_route_workload_segment_retasking_enabled": bool(
                gate.get("dynamic_public_route_workload_segment_retasking_enabled", False)
            ),
            "dynamic_public_route_workload_agent_segment_ids": [
                int(value) for value in (gate.get("dynamic_public_route_workload_agent_segment_ids") or [])
            ],
            "dynamic_public_route_observed_cell_count": int(
                gate.get("dynamic_public_route_observed_cell_count") or 0
            ),
            "dynamic_public_route_sampled_viewpoint_cell_count": int(
                gate.get("dynamic_public_route_sampled_viewpoint_cell_count") or 0
            ),
            "post_confirm_sentinel_reassignment_enabled": bool(
                gate.get("post_confirm_sentinel_reassignment_enabled")
            ),
            "post_confirm_sentinel_mode": str(gate.get("post_confirm_sentinel_mode") or ""),
            "post_confirm_sentinel_coverage_retention_local_enabled": bool(
                gate.get("post_confirm_sentinel_coverage_retention_local_enabled")
            ),
            "post_confirm_sentinel_coverage_retention_fallback_enabled": bool(
                gate.get("post_confirm_sentinel_coverage_retention_fallback_enabled")
            ),
            "post_confirm_sentinel_coverage_retention_max_distance_m": float(
                gate.get("post_confirm_sentinel_coverage_retention_max_distance_m") or 0.0
            ),
            "post_confirm_sentinel_coverage_retention_min_info_gain": float(
                gate.get("post_confirm_sentinel_coverage_retention_min_info_gain") or 0.0
            ),
            "post_confirm_sentinel_coverage_retention_sector_weight": float(
                gate.get("post_confirm_sentinel_coverage_retention_sector_weight") or 0.0
            ),
            "post_confirm_sentinel_coverage_retention_assignment_count": int(
                gate.get("post_confirm_sentinel_coverage_retention_assignment_count") or 0
            ),
            "post_confirm_sentinel_coverage_retention_fallback_count": int(
                gate.get("post_confirm_sentinel_coverage_retention_fallback_count") or 0
            ),
            "post_confirm_sentinel_reassignment_count": int(
                gate.get("post_confirm_sentinel_reassignment_count") or 0
            ),
            "post_confirm_preserved_semantic_east_high_tail_queue_count": int(
                gate.get("post_confirm_preserved_semantic_east_high_tail_queue_count") or 0
            ),
            "post_confirm_preserved_active_semantic_east_high_goal_count": int(
                gate.get("post_confirm_preserved_active_semantic_east_high_goal_count") or 0
            ),
            "post_confirm_preserve_active_public_goal_enabled": bool(
                gate.get("post_confirm_preserve_active_public_goal_enabled")
            ),
            "post_confirm_preserve_active_public_goal_max_count": int(
                gate.get("post_confirm_preserve_active_public_goal_max_count") or 0
            ),
            "post_confirm_preserve_active_public_goal_min_info_gain": float(
                gate.get("post_confirm_preserve_active_public_goal_min_info_gain") or 0.0
            ),
            "post_confirm_preserve_active_public_goal_max_distance_m": float(
                gate.get("post_confirm_preserve_active_public_goal_max_distance_m") or 0.0
            ),
            "post_confirm_preserve_active_public_goal_min_confirmed_count": int(
                gate.get("post_confirm_preserve_active_public_goal_min_confirmed_count") or 0
            ),
            "post_confirm_active_public_goal_frontier_commitment_exception_enabled": bool(
                gate.get("post_confirm_active_public_goal_frontier_commitment_exception_enabled")
            ),
            "post_confirm_active_public_goal_frontier_commitment_exception_count": int(
                gate.get("post_confirm_active_public_goal_frontier_commitment_exception_count") or 0
            ),
            "post_confirm_active_public_goal_reseed_protection_enabled": bool(
                gate.get("post_confirm_active_public_goal_reseed_protection_enabled")
            ),
            "post_confirm_active_public_goal_reseed_protection_max_age_updates": int(
                gate.get("post_confirm_active_public_goal_reseed_protection_max_age_updates") or 0
            ),
            "post_confirm_preserve_active_public_goal_chain_source_enabled": bool(
                gate.get("post_confirm_preserve_active_public_goal_chain_source_enabled")
            ),
            "post_confirm_preserved_active_public_goal_count": int(
                gate.get("post_confirm_preserved_active_public_goal_count") or 0
            ),
            "post_confirm_preserved_active_public_goal_info_gain_sum": float(
                gate.get("post_confirm_preserved_active_public_goal_info_gain_sum") or 0.0
            ),
            "post_confirm_sentinel_route_tail_reservation_enabled": bool(
                gate.get("post_confirm_sentinel_route_tail_reservation_enabled")
            ),
            "post_confirm_sentinel_route_tail_reservation_is_soft": bool(
                gate.get("post_confirm_sentinel_route_tail_reservation_is_soft")
            ),
            "post_confirm_sentinel_route_tail_reserved_cell_count_sum": int(
                gate.get("post_confirm_sentinel_route_tail_reserved_cell_count_sum") or 0
            ),
            "post_confirm_sentinel_hard_reserved_cell_count_sum": int(
                gate.get("post_confirm_sentinel_hard_reserved_cell_count_sum") or 0
            ),
            "post_confirm_sentinel_soft_reserved_cell_count_sum": int(
                gate.get("post_confirm_sentinel_soft_reserved_cell_count_sum") or 0
            ),
            "post_confirm_sentinel_scoring_reserved_cell_count_sum": int(
                gate.get("post_confirm_sentinel_scoring_reserved_cell_count_sum") or 0
            ),
            "post_confirm_sentinel_hold_event_count": int(
                gate.get("post_confirm_sentinel_hold_event_count") or 0
            ),
            "post_confirm_sentinel_no_regret_public_utility_gate_enabled": bool(
                gate.get("post_confirm_sentinel_no_regret_public_utility_gate_enabled")
            ),
            "post_confirm_sentinel_no_regret_fallback_count": int(
                gate.get("post_confirm_sentinel_no_regret_fallback_count") or 0
            ),
            "post_confirm_sentinel_no_regret_max_regret": float(
                gate.get("post_confirm_sentinel_no_regret_max_regret") or 0.0
            ),
            "post_confirm_sentinel_semantic_authority_gate_enabled": bool(
                gate.get("post_confirm_sentinel_semantic_authority_gate_enabled")
            ),
            "post_confirm_sentinel_semantic_authority_max_overrides_config": int(
                gate.get("post_confirm_sentinel_semantic_authority_max_overrides_config") or -1
            ),
            "post_confirm_sentinel_semantic_authority_gate_pass_count": int(
                gate.get("post_confirm_sentinel_semantic_authority_gate_pass_count") or 0
            ),
            "post_confirm_sentinel_semantic_authority_override_count": int(
                gate.get("post_confirm_sentinel_semantic_authority_override_count") or 0
            ),
            "post_confirm_sentinel_semantic_authority_budget_block_count": int(
                gate.get("post_confirm_sentinel_semantic_authority_budget_block_count") or 0
            ),
            "post_confirm_sentinel_semantic_authority_override_used_count": int(
                gate.get("post_confirm_sentinel_semantic_authority_override_used_count") or 0
            ),
            "post_confirm_sentinel_target_coordinates_used": bool(
                gate.get("post_confirm_sentinel_target_coordinates_used")
            ),
            "descriptor_route_agent_segment_ids": gate.get("descriptor_route_agent_segment_ids"),
            "descriptor_route_agent_directions": gate.get("descriptor_route_agent_directions"),
            "descriptor_route_phase_offsets": gate.get("descriptor_route_phase_offsets"),
            "archive_cell_id": _sha256_text(json.dumps(gate.get("realized_descriptor") or [], sort_keys=True))[:12],
            "oracle_upper_bound": bool(gate.get("oracle_upper_bound")),
            "planner_uses_hidden_target_coordinates": bool(gate.get("planner_uses_hidden_target_coordinates")),
            "fair_baseline": bool(gate.get("fair_baseline")),
        }
    )
    # Search quality should reward legal target discovery, but it must not hide
    # slow first detection.  Earlier E9 pilots could make methods with very
    # different first-detection latency look nearly identical because only
    # time_to_all was penalized.
    quality = (
        12.0 * float(payload["targets_confirmed"])
        + 3.0 * float(payload["targets_found"])
        + 4.0 * float(payload.get("explored_area_ratio") or 0.0)
        - 0.05 * float(payload.get("time_to_first_target_s") or 300.0)
        - 0.035 * float(payload.get("time_to_all_targets_s") or 300.0)
        - 100.0 * max(0.0, float(payload.get("max_contact_force_n") or 0.0) - 0.20)
        - 100.0 * float(payload.get("trajectory_segment_collision_count") or 0)
    )
    payload["quality"] = float(quality)
    payload["quality_formula_version"] = "v3_first_detection_all_confirm_and_no_tunneling"
    return payload


def _load_existing_row_summary(row: dict[str, Any], row_dir: Path, command: list[str]) -> dict[str, Any] | None:
    gate_path = row_dir / "gate_decision.json"
    row_summary_path = row_dir / "row_summary.json"
    process_log = row_dir / "isaaclab_process.log"
    if gate_path.is_file():
        old_returncode = 0
        if row_summary_path.is_file():
            try:
                old_returncode = int((_read_json(row_summary_path)).get("returncode", 0))
            except Exception:
                old_returncode = 0
        summary = _summarize_gate(row, row_dir, old_returncode, command)
        summary["row_reused_from_existing"] = True
        if process_log.is_file():
            summary["process_log"] = str(process_log)
        return summary
    if row_summary_path.is_file():
        summary = _read_json(row_summary_path)
        summary["row_reused_from_existing"] = True
        if "row_execution_ok" not in summary:
            summary["row_execution_ok"] = False
        if "row_task_success" not in summary:
            summary["row_task_success"] = False
        return summary
    return None


def _aggregate(
    rows: list[dict[str, Any]],
    *,
    expected_row_count: int,
    canonical_full_matrix_selected: bool,
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for method in METHODS:
        subset = [row for row in rows if row.get("method") == method]
        cells = {str(row.get("archive_cell_id")) for row in subset if row.get("archive_cell_id")}
        best_by_cell: dict[str, float] = {}
        for row in subset:
            cell = str(row.get("archive_cell_id"))
            best_by_cell[cell] = max(best_by_cell.get(cell, -1.0e9), float(row.get("quality", 0.0)))
        summary[method] = {
            "row_count": len(subset),
            "execution_ok_count": sum(1 for row in subset if row.get("row_execution_ok")),
            "task_success_count": sum(1 for row in subset if row.get("row_task_success")),
            "targets_found_mean": _finite_mean([float(row.get("targets_found", 0)) for row in subset]),
            "targets_confirmed_mean": _finite_mean([float(row.get("targets_confirmed", 0)) for row in subset]),
            "target_completion_ratio_mean": _finite_mean(
                [float(row.get("target_completion_ratio", 0.0)) for row in subset]
            ),
            "success_all_targets_confirmed_rate": _finite_mean(
                [1.0 if row.get("success_all_targets_confirmed") else 0.0 for row in subset]
            ),
            "success_4of4_confirmed_rate": _finite_mean([1.0 if row.get("success_4of4_confirmed") else 0.0 for row in subset]),
            "time_to_first_target_s_mean": _finite_mean(
                [float(row["time_to_first_target_s"]) for row in subset if row.get("time_to_first_target_s") is not None]
            ),
            "time_to_all_targets_s_mean": _finite_mean(
                [float(row["time_to_all_targets_s"]) for row in subset if row.get("time_to_all_targets_s") is not None]
            ),
            "explored_area_ratio_mean": _finite_mean(
                [float(row["explored_area_ratio"]) for row in subset if row.get("explored_area_ratio") is not None]
            ),
            "online_map_observed_count_mean": _finite_mean(
                [
                    float(row["online_map_observed_count"])
                    for row in subset
                    if row.get("online_map_observed_count") is not None
                ]
            ),
            "online_map_free_count_mean": _finite_mean(
                [float(row["online_map_free_count"]) for row in subset if row.get("online_map_free_count") is not None]
            ),
            "online_map_occupied_count_mean": _finite_mean(
                [
                    float(row["online_map_occupied_count"])
                    for row in subset
                    if row.get("online_map_occupied_count") is not None
                ]
            ),
            "online_map_unknown_count_mean": _finite_mean(
                [
                    float(row["online_map_unknown_count"])
                    for row in subset
                    if row.get("online_map_unknown_count") is not None
                ]
            ),
            "online_map_capacity_mean": _finite_mean(
                [float(row["online_map_capacity"]) for row in subset if row.get("online_map_capacity") is not None]
            ),
            "online_map_policy_receives_full_map_rate": _finite_mean(
                [1.0 if row.get("online_map_policy_receives_full_map") else 0.0 for row in subset]
            ),
            "online_map_source_count": len(
                {str(row.get("online_map_source")) for row in subset if row.get("online_map_source")}
            ),
            "archive_cell_count": len(cells),
            "team_route_sequence_hash_count": len(
                {str(row.get("team_route_sequence_hash")) for row in subset if row.get("team_route_sequence_hash")}
            ),
            "actor_raw_route_hash_count": len(
                {str(row.get("actor_raw_route_hash")) for row in subset if row.get("actor_raw_route_hash")}
            ),
            "public_route_planner_hash_count": len(
                {str(row.get("public_route_planner_hash")) for row in subset if row.get("public_route_planner_hash")}
            ),
            "pre_safety_command_hash_count": len(
                {str(row.get("pre_safety_command_hash")) for row in subset if row.get("pre_safety_command_hash")}
            ),
            "post_safety_command_hash_count": len(
                {str(row.get("post_safety_command_hash")) for row in subset if row.get("post_safety_command_hash")}
            ),
            "executed_trajectory_hash_count": len(
                {str(row.get("executed_trajectory_hash")) for row in subset if row.get("executed_trajectory_hash")}
            ),
            "descriptor_route_coupling_hash_count": len(
                {
                    str(row.get("descriptor_route_coupling_mechanical_hash"))
                    for row in subset
                    if row.get("descriptor_route_coupling_mechanical_hash")
                }
            ),
            "descriptor_route_coupling_active_rate": _finite_mean(
                [1.0 if row.get("descriptor_route_coupling_active") else 0.0 for row in subset]
            ),
            "descriptor_utility_route_bias_active_rate": _finite_mean(
                [1.0 if row.get("descriptor_utility_route_bias_active") else 0.0 for row in subset]
            ),
            "descriptor_sector_route_balance_active_rate": _finite_mean(
                [1.0 if row.get("descriptor_sector_route_balance_active") else 0.0 for row in subset]
            ),
            "actor_frontier_route_starts_active_rate": _finite_mean(
                [1.0 if row.get("actor_frontier_route_starts_active") else 0.0 for row in subset]
            ),
            "t32_descriptor_cell_ranker_route_starts_enabled_rate": _finite_mean(
                [
                    1.0 if row.get("t32_descriptor_cell_ranker_route_starts_enabled") else 0.0
                    for row in subset
                ]
            ),
            "t32_descriptor_cell_ranker_route_starts_active_rate": _finite_mean(
                [
                    1.0 if row.get("t32_descriptor_cell_ranker_route_starts_active") else 0.0
                    for row in subset
                ]
            ),
            "t32_descriptor_cell_ranker_assignment_hash_count": len(
                {
                    str(row.get("t32_descriptor_cell_ranker_assignment_hash"))
                    for row in subset
                    if row.get("t32_descriptor_cell_ranker_assignment_hash")
                }
            ),
            "t32_descriptor_cell_ranker_target_coordinates_used_rate": _finite_mean(
                [
                    1.0 if row.get("t32_descriptor_cell_ranker_target_coordinates_used") else 0.0
                    for row in subset
                ]
            ),
            "t32_descriptor_cell_ranker_assignment_count_mean": _finite_mean(
                [
                    float(row["t32_descriptor_cell_ranker_assignment_count"])
                    for row in subset
                    if row.get("t32_descriptor_cell_ranker_assignment_count") is not None
                ]
            ),
            "t32_descriptor_cell_ranker_selected_rank_max_mean": _finite_mean(
                [
                    float(row["t32_descriptor_cell_ranker_selected_rank_max"])
                    for row in subset
                    if row.get("t32_descriptor_cell_ranker_selected_rank_max") is not None
                ]
            ),
            "t32_descriptor_cell_ranker_selected_probability_min_mean": _finite_mean(
                [
                    float(row["t32_descriptor_cell_ranker_selected_probability_min"])
                    for row in subset
                    if row.get("t32_descriptor_cell_ranker_selected_probability_min") is not None
                ]
            ),
            "t32_descriptor_cell_ranker_selected_base_xy_shift_max_mean": _finite_mean(
                [
                    float(row["t32_descriptor_cell_ranker_selected_base_xy_shift_max_m"])
                    for row in subset
                    if row.get("t32_descriptor_cell_ranker_selected_base_xy_shift_max_m") is not None
                ]
            ),
            "t32_descriptor_cell_ranker_base_score_margin_reject_count_mean": _finite_mean(
                [
                    float(row["t32_descriptor_cell_ranker_base_score_margin_reject_count"])
                    for row in subset
                    if row.get("t32_descriptor_cell_ranker_base_score_margin_reject_count") is not None
                ]
            ),
            "t32_descriptor_cell_ranker_selected_score_margin_min_mean": _finite_mean(
                [
                    float(row["t32_descriptor_cell_ranker_selected_score_margin_min"])
                    for row in subset
                    if row.get("t32_descriptor_cell_ranker_selected_score_margin_min") is not None
                ]
            ),
            "t32_descriptor_cell_ranker_selected_score_margin_max_mean": _finite_mean(
                [
                    float(row["t32_descriptor_cell_ranker_selected_score_margin_max"])
                    for row in subset
                    if row.get("t32_descriptor_cell_ranker_selected_score_margin_max") is not None
                ]
            ),
            "t32_descriptor_override_ranker_route_starts_enabled_rate": _finite_mean(
                [
                    1.0 if row.get("t32_descriptor_override_ranker_route_starts_enabled") else 0.0
                    for row in subset
                ]
            ),
            "t32_descriptor_override_ranker_route_starts_active_rate": _finite_mean(
                [
                    1.0 if row.get("t32_descriptor_override_ranker_route_starts_active") else 0.0
                    for row in subset
                ]
            ),
            "t32_descriptor_override_ranker_assignment_hash_count": len(
                {
                    str(row.get("t32_descriptor_override_ranker_assignment_hash"))
                    for row in subset
                    if row.get("t32_descriptor_override_ranker_assignment_hash")
                }
            ),
            "t32_descriptor_override_ranker_target_coordinates_used_rate": _finite_mean(
                [
                    1.0 if row.get("t32_descriptor_override_ranker_target_coordinates_used") else 0.0
                    for row in subset
                ]
            ),
            "t32_descriptor_override_ranker_assignment_count_mean": _finite_mean(
                [
                    float(row["t32_descriptor_override_ranker_assignment_count"])
                    for row in subset
                    if row.get("t32_descriptor_override_ranker_assignment_count") is not None
                ]
            ),
            "t32_descriptor_override_ranker_selected_rank_max_mean": _finite_mean(
                [
                    float(row["t32_descriptor_override_ranker_selected_rank_max"])
                    for row in subset
                    if row.get("t32_descriptor_override_ranker_selected_rank_max") is not None
                ]
            ),
            "t32_descriptor_override_ranker_selected_probability_min_mean": _finite_mean(
                [
                    float(row["t32_descriptor_override_ranker_selected_probability_min"])
                    for row in subset
                    if row.get("t32_descriptor_override_ranker_selected_probability_min") is not None
                ]
            ),
            "t32_descriptor_override_ranker_selected_base_probability_max_mean": _finite_mean(
                [
                    float(row["t32_descriptor_override_ranker_selected_base_probability_max"])
                    for row in subset
                    if row.get("t32_descriptor_override_ranker_selected_base_probability_max") is not None
                ]
            ),
            "t32_descriptor_override_ranker_selected_base_xy_shift_max_mean": _finite_mean(
                [
                    float(row["t32_descriptor_override_ranker_selected_base_xy_shift_max_m"])
                    for row in subset
                    if row.get("t32_descriptor_override_ranker_selected_base_xy_shift_max_m") is not None
                ]
            ),
            "t32_descriptor_override_ranker_rejection_count_sum_mean": _finite_mean(
                [
                    float(row["t32_descriptor_override_ranker_rejection_count_sum"])
                    for row in subset
                    if row.get("t32_descriptor_override_ranker_rejection_count_sum") is not None
                ]
            ),
            "dynamic_public_route_descriptor_residual_scale_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_descriptor_residual_scale"])
                    for row in subset
                    if row.get("dynamic_public_route_descriptor_residual_scale") is not None
                ]
            ),
            "dynamic_public_route_descriptor_residual_scale_requested_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_descriptor_residual_scale_requested"])
                    for row in subset
                    if row.get("dynamic_public_route_descriptor_residual_scale_requested") is not None
                ]
            ),
            "dynamic_public_route_descriptor_residual_enabled_rate": _finite_mean(
                [
                    1.0 if row.get("dynamic_public_route_descriptor_residual_enabled") else 0.0
                    for row in subset
                ]
            ),
            "dynamic_public_route_descriptor_effective_l1_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_descriptor_effective_l1"])
                    for row in subset
                    if row.get("dynamic_public_route_descriptor_effective_l1") is not None
                ]
            ),
            "dynamic_public_route_descriptor_raw_revisit_pressure_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_descriptor_raw_revisit_pressure"])
                    for row in subset
                    if row.get("dynamic_public_route_descriptor_raw_revisit_pressure") is not None
                ]
            ),
            "dynamic_public_route_descriptor_anti_revisit_pressure_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_descriptor_anti_revisit_pressure"])
                    for row in subset
                    if row.get("dynamic_public_route_descriptor_anti_revisit_pressure") is not None
                ]
            ),
            "dynamic_public_route_no_regret_public_utility_max_regret_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_no_regret_public_utility_max_regret"])
                    for row in subset
                    if row.get("dynamic_public_route_no_regret_public_utility_max_regret") is not None
                ]
            ),
            "dynamic_public_route_no_regret_public_utility_max_regret_ratio_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_no_regret_public_utility_max_regret_ratio"])
                    for row in subset
                    if row.get("dynamic_public_route_no_regret_public_utility_max_regret_ratio") is not None
                ]
            ),
            "dynamic_public_route_coverage_retention_telemetry_enabled_rate": _finite_mean(
                [
                    1.0
                    if row.get("dynamic_public_route_coverage_retention_telemetry_enabled")
                    else 0.0
                    for row in subset
                ]
            ),
            "dynamic_public_route_coverage_retention_computation_enabled_rate": _finite_mean(
                [
                    1.0
                    if row.get("dynamic_public_route_coverage_retention_computation_enabled")
                    else 0.0
                    for row in subset
                ]
            ),
            "dynamic_public_route_coverage_retention_authority_enabled_rate": _finite_mean(
                [
                    1.0
                    if row.get("dynamic_public_route_coverage_retention_authority_enabled")
                    else 0.0
                    for row in subset
                ]
            ),
            "dynamic_public_route_coverage_retention_tail_queue_enabled_rate": _finite_mean(
                [
                    1.0
                    if row.get("dynamic_public_route_coverage_retention_tail_queue_enabled")
                    else 0.0
                    for row in subset
                ]
            ),
            "dynamic_public_route_coverage_retention_authority_count_sum": int(
                sum(
                    int(row.get("dynamic_public_route_coverage_retention_authority_count") or 0)
                    for row in subset
                )
            ),
            "dynamic_public_route_coverage_retention_tail_queue_candidate_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_coverage_retention_tail_queue_candidate_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_coverage_retention_tail_queue_applied_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_coverage_retention_tail_queue_applied_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_coverage_retention_tail_queue_route_length_blocked_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_coverage_retention_tail_queue_route_length_blocked_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_coverage_retention_tail_queue_preserved_after_timeout_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_coverage_retention_tail_queue_preserved_after_timeout_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_coverage_retention_tail_queue_advance_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_coverage_retention_tail_queue_advance_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_semantic_east_high_tail_queue_enabled_rate": _finite_mean(
                [
                    1.0
                    if row.get("dynamic_public_route_semantic_east_high_tail_queue_enabled")
                    else 0.0
                    for row in subset
                ]
            ),
            "dynamic_public_route_semantic_east_high_tail_queue_candidate_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_semantic_east_high_tail_queue_candidate_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_semantic_east_high_tail_queue_applied_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_semantic_east_high_tail_queue_applied_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_semantic_east_high_tail_queue_selection_source_blocked_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_semantic_east_high_tail_queue_selection_source_blocked_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_semantic_east_high_tail_queue_route_length_blocked_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_semantic_east_high_tail_queue_route_length_blocked_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_semantic_east_high_tail_queue_preserved_after_timeout_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_semantic_east_high_tail_queue_preserved_after_timeout_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_semantic_east_high_tail_queue_advance_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_semantic_east_high_tail_queue_advance_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_semantic_east_high_local_cluster_enabled_rate": _finite_mean(
                [
                    1.0
                    if row.get("dynamic_public_route_semantic_east_high_local_cluster_enabled")
                    else 0.0
                    for row in subset
                ]
            ),
            "dynamic_public_route_semantic_east_high_local_cluster_source_tail_enabled_rate": _finite_mean(
                [
                    1.0
                    if row.get(
                        "dynamic_public_route_semantic_east_high_local_cluster_source_tail_enabled"
                    )
                    else 0.0
                    for row in subset
                    if row.get("dynamic_public_route_semantic_east_high_local_cluster_enabled")
                ]
            ),
            "dynamic_public_route_semantic_east_high_local_cluster_count_sum": int(
                sum(
                    int(row.get("dynamic_public_route_semantic_east_high_local_cluster_count") or 0)
                    for row in subset
                )
            ),
            "dynamic_public_route_semantic_east_high_local_cluster_appended_cell_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_semantic_east_high_local_cluster_appended_cell_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_semantic_east_high_local_cluster_fanout_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_semantic_east_high_local_cluster_fanout_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_semantic_east_high_local_cluster_source_tail_suppressed_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_semantic_east_high_local_cluster_source_tail_suppressed_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_semantic_east_high_local_cluster_source_tail_task_phase_blocked_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_semantic_east_high_local_cluster_source_tail_task_phase_blocked_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_semantic_east_high_suppressed_source_prefix_enabled_rate": _finite_mean(
                [
                    1.0
                    if row.get(
                        "dynamic_public_route_semantic_east_high_suppressed_source_prefix_enabled"
                    )
                    else 0.0
                    for row in subset
                ]
            ),
            "dynamic_public_route_semantic_east_high_suppressed_source_prefix_max_cells_mean": _finite_mean(
                [
                    float(
                        row[
                            "dynamic_public_route_semantic_east_high_suppressed_source_prefix_max_cells"
                        ]
                    )
                    for row in subset
                    if row.get(
                        "dynamic_public_route_semantic_east_high_suppressed_source_prefix_max_cells"
                    )
                    is not None
                ]
            ),
            "dynamic_public_route_semantic_east_high_suppressed_source_prefix_max_route_length_m_mean": _finite_mean(
                [
                    float(
                        row[
                            "dynamic_public_route_semantic_east_high_suppressed_source_prefix_max_route_length_m"
                        ]
                    )
                    for row in subset
                    if row.get(
                        "dynamic_public_route_semantic_east_high_suppressed_source_prefix_max_route_length_m"
                    )
                    is not None
                ]
            ),
            "dynamic_public_route_semantic_east_high_suppressed_source_prefix_candidate_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_semantic_east_high_suppressed_source_prefix_candidate_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_semantic_east_high_suppressed_source_prefix_applied_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_semantic_east_high_suppressed_source_prefix_applied_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_semantic_east_high_suppressed_source_prefix_route_length_blocked_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_semantic_east_high_suppressed_source_prefix_route_length_blocked_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_coverage_retention_noop_authority_candidate_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_coverage_retention_noop_authority_candidate_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_coverage_retention_would_select_if_authority_enabled_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_coverage_retention_would_select_if_authority_enabled_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_coverage_retention_changes_default_candidate_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_coverage_retention_changes_default_candidate_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_coverage_retention_regret_blocked_candidate_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_coverage_retention_regret_blocked_candidate_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_coverage_retention_quiet_blocked_candidate_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_coverage_retention_quiet_blocked_candidate_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_coverage_retention_evaluation_preempted_by_prior_authority_count_sum": int(
                sum(
                    int(
                        row.get(
                            "dynamic_public_route_coverage_retention_evaluation_preempted_by_prior_authority_count"
                        )
                        or 0
                    )
                    for row in subset
                )
            ),
            "dynamic_public_route_coverage_retention_min_neutral_regret_to_change_default_min": (
                min(
                    float(
                        row.get(
                            "dynamic_public_route_coverage_retention_min_neutral_regret_to_change_default"
                        )
                    )
                    for row in subset
                    if row.get(
                        "dynamic_public_route_coverage_retention_min_neutral_regret_to_change_default"
                    )
                    is not None
                )
                if any(
                    row.get(
                        "dynamic_public_route_coverage_retention_min_neutral_regret_to_change_default"
                    )
                    is not None
                    for row in subset
                )
                else None
            ),
            "dynamic_public_route_coverage_retention_max_priority_change_default_max": (
                max(
                    float(
                        row.get(
                            "dynamic_public_route_coverage_retention_max_priority_change_default"
                        )
                        or 0.0
                    )
                    for row in subset
                )
                if subset
                else 0.0
            ),
            "dynamic_public_route_coverage_retention_target_coordinates_used_rate": _finite_mean(
                [
                    1.0
                    if row.get("dynamic_public_route_coverage_retention_target_coordinates_used")
                    else 0.0
                    for row in subset
                ]
            ),
            "dynamic_public_route_coverage_retention_best_candidate_priority_max": (
                max(
                    float(
                        row.get("dynamic_public_route_coverage_retention_best_candidate_priority")
                        or 0.0
                    )
                    for row in subset
                )
                if subset
                else 0.0
            ),
            "dynamic_public_route_coverage_retention_min_priority_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_coverage_retention_min_priority"])
                    for row in subset
                    if row.get("dynamic_public_route_coverage_retention_min_priority")
                    is not None
                ]
            ),
            "dynamic_public_route_coverage_retention_max_neutral_regret_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_coverage_retention_max_neutral_regret"])
                    for row in subset
                    if row.get("dynamic_public_route_coverage_retention_max_neutral_regret")
                    is not None
                ]
            ),
            "dynamic_public_route_coverage_retention_tail_queue_max_neutral_regret_mean": _finite_mean(
                [
                    float(
                        row[
                            "dynamic_public_route_coverage_retention_tail_queue_max_neutral_regret"
                        ]
                    )
                    for row in subset
                    if row.get(
                        "dynamic_public_route_coverage_retention_tail_queue_max_neutral_regret"
                    )
                    is not None
                ]
            ),
            "dynamic_public_route_coverage_retention_tail_queue_max_route_length_m_mean": _finite_mean(
                [
                    float(
                        row[
                            "dynamic_public_route_coverage_retention_tail_queue_max_route_length_m"
                        ]
                    )
                    for row in subset
                    if row.get(
                        "dynamic_public_route_coverage_retention_tail_queue_max_route_length_m"
                    )
                    is not None
                ]
            ),
            "dynamic_public_route_coverage_retention_min_no_discovery_updates_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_coverage_retention_min_no_discovery_updates"])
                    for row in subset
                    if row.get("dynamic_public_route_coverage_retention_min_no_discovery_updates")
                    is not None
                ]
            ),
            "dynamic_public_route_semantic_volume_debt_enabled_rate": _finite_mean(
                [
                    1.0 if row.get("dynamic_public_route_semantic_volume_debt_enabled") else 0.0
                    for row in subset
                ]
            ),
            "dynamic_public_route_semantic_volume_debt_gate_pass_rate": _finite_mean(
                [
                    1.0 if row.get("dynamic_public_route_semantic_volume_debt_gate_pass") else 0.0
                    for row in subset
                ]
            ),
            "dynamic_public_route_semantic_volume_debt_authority_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_semantic_volume_debt_authority"])
                    for row in subset
                    if row.get("dynamic_public_route_semantic_volume_debt_authority") is not None
                ]
            ),
            "dynamic_public_route_semantic_volume_debt_weight_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_semantic_volume_debt_weight"])
                    for row in subset
                    if row.get("dynamic_public_route_semantic_volume_debt_weight") is not None
                ]
            ),
            "dynamic_public_route_neutral_volume_debt_weight_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_neutral_volume_debt_weight"])
                    for row in subset
                    if row.get("dynamic_public_route_neutral_volume_debt_weight") is not None
                ]
            ),
            "dynamic_public_route_semantic_volume_debt_revisit_window_updates_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_semantic_volume_debt_revisit_window_updates"])
                    for row in subset
                    if row.get("dynamic_public_route_semantic_volume_debt_revisit_window_updates") is not None
                ]
            ),
            "dynamic_public_route_semantic_volume_debt_revisit_penalty_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_semantic_volume_debt_revisit_penalty"])
                    for row in subset
                    if row.get("dynamic_public_route_semantic_volume_debt_revisit_penalty") is not None
                ]
            ),
            "dynamic_public_route_semantic_volume_debt_cumulative_revisit_weight_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_semantic_volume_debt_cumulative_revisit_weight"])
                    for row in subset
                    if row.get("dynamic_public_route_semantic_volume_debt_cumulative_revisit_weight") is not None
                ]
            ),
            "dynamic_public_route_semantic_volume_debt_east_high_bonus_weight_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_semantic_volume_debt_east_high_bonus_weight"])
                    for row in subset
                    if row.get("dynamic_public_route_semantic_volume_debt_east_high_bonus_weight") is not None
                ]
            ),
            "dynamic_public_route_semantic_volume_debt_east_high_max_neutral_regret_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_semantic_volume_debt_east_high_max_neutral_regret"])
                    for row in subset
                    if row.get("dynamic_public_route_semantic_volume_debt_east_high_max_neutral_regret") is not None
                ]
            ),
            "dynamic_public_route_semantic_descriptor_public_info_max_neutral_regret_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_semantic_descriptor_public_info_max_neutral_regret"])
                    for row in subset
                    if row.get("dynamic_public_route_semantic_descriptor_public_info_max_neutral_regret")
                    is not None
                ]
            ),
            "dynamic_public_route_semantic_volume_debt_low_altitude_bonus_weight_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_semantic_volume_debt_low_altitude_bonus_weight"])
                    for row in subset
                    if row.get("dynamic_public_route_semantic_volume_debt_low_altitude_bonus_weight") is not None
                ]
            ),
            "dynamic_public_route_semantic_volume_debt_low_altitude_max_neutral_regret_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_semantic_volume_debt_low_altitude_max_neutral_regret"])
                    for row in subset
                    if row.get("dynamic_public_route_semantic_volume_debt_low_altitude_max_neutral_regret")
                    is not None
                ]
            ),
            "dynamic_public_route_high_over_low_revisit_telemetry_enabled_rate": _finite_mean(
                [
                    1.0 if row.get("dynamic_public_route_high_over_low_revisit_telemetry_enabled") else 0.0
                    for row in subset
                ]
            ),
            "dynamic_public_route_high_over_low_revisit_authority_enabled_rate": _finite_mean(
                [
                    1.0 if row.get("dynamic_public_route_high_over_low_revisit_authority_enabled") else 0.0
                    for row in subset
                ]
            ),
            "dynamic_public_route_high_over_low_revisit_authority_gate_pass_rate": _finite_mean(
                [
                    1.0 if row.get("dynamic_public_route_high_over_low_revisit_authority_gate_pass") else 0.0
                    for row in subset
                ]
            ),
            "dynamic_public_route_high_over_low_revisit_authority_off_cycle_window_rate": _finite_mean(
                [
                    1.0
                    if row.get("dynamic_public_route_high_over_low_revisit_authority_off_cycle_window")
                    else 0.0
                    for row in subset
                ]
            ),
            "dynamic_public_route_high_over_low_revisit_authority_count_sum": int(
                sum(
                    int(row.get("dynamic_public_route_high_over_low_revisit_authority_count", 0) or 0)
                    for row in subset
                )
            ),
            "dynamic_public_route_high_over_low_revisit_authority_min_priority_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_high_over_low_revisit_authority_min_priority"])
                    for row in subset
                    if row.get("dynamic_public_route_high_over_low_revisit_authority_min_priority") is not None
                ]
            ),
            "dynamic_public_route_high_over_low_revisit_authority_max_neutral_regret_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_high_over_low_revisit_authority_max_neutral_regret"])
                    for row in subset
                    if row.get("dynamic_public_route_high_over_low_revisit_authority_max_neutral_regret")
                    is not None
                ]
            ),
            "dynamic_public_route_high_over_low_revisit_authority_min_age_updates_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_high_over_low_revisit_authority_min_age_updates"])
                    for row in subset
                    if row.get("dynamic_public_route_high_over_low_revisit_authority_min_age_updates")
                    is not None
                ]
            ),
            "dynamic_public_route_high_over_low_revisit_debt_cell_descent_max_z_step_m_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_high_over_low_revisit_debt_cell_descent_max_z_step_m"])
                    for row in subset
                    if row.get("dynamic_public_route_high_over_low_revisit_debt_cell_descent_max_z_step_m")
                    is not None
                ]
            ),
            "dynamic_public_route_high_over_low_revisit_target_coordinates_used_rate": _finite_mean(
                [
                    1.0 if row.get("dynamic_public_route_high_over_low_revisit_target_coordinates_used") else 0.0
                    for row in subset
                ]
            ),
            "dynamic_public_route_high_over_low_revisit_debt_count_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_high_over_low_revisit_debt_count"])
                    for row in subset
                    if row.get("dynamic_public_route_high_over_low_revisit_debt_count") is not None
                ]
            ),
            "dynamic_public_route_high_over_low_revisit_debt_sector_count_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_high_over_low_revisit_debt_sector_count"])
                    for row in subset
                    if row.get("dynamic_public_route_high_over_low_revisit_debt_sector_count") is not None
                ]
            ),
            "dynamic_public_route_high_over_low_revisit_best_debt_priority_max": (
                max(
                    float(row.get("dynamic_public_route_high_over_low_revisit_best_debt_priority") or 0.0)
                    for row in subset
                )
                if subset
                else 0.0
            ),
            "dynamic_public_route_high_over_low_revisit_best_candidate_priority_max": (
                max(
                    float(row.get("dynamic_public_route_high_over_low_revisit_best_candidate_priority") or 0.0)
                    for row in subset
                )
                if subset
                else 0.0
            ),
            "dynamic_public_route_semantic_east_high_floor_exception_enabled_rate": _finite_mean(
                [
                    1.0
                    if row.get("dynamic_public_route_semantic_east_high_floor_exception_enabled")
                    else 0.0
                    for row in subset
                ]
            ),
            "dynamic_public_route_semantic_east_high_floor_exception_min_low_mid_agents_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_semantic_east_high_floor_exception_min_low_mid_agents"])
                    for row in subset
                    if row.get("dynamic_public_route_semantic_east_high_floor_exception_min_low_mid_agents")
                    is not None
                ]
            ),
            "dynamic_public_route_semantic_east_high_floor_exception_min_update_mean": _finite_mean(
                [
                    float(row["dynamic_public_route_semantic_east_high_floor_exception_min_update"])
                    for row in subset
                    if row.get("dynamic_public_route_semantic_east_high_floor_exception_min_update")
                    is not None
                ]
            ),
            "dynamic_public_route_semantic_east_high_floor_exception_count_sum": int(
                sum(
                    int(row.get("dynamic_public_route_semantic_east_high_floor_exception_count", 0) or 0)
                    for row in subset
                )
            ),
            "descriptor_workload_segment_retasking_enabled_rate": _finite_mean(
                [1.0 if row.get("descriptor_workload_segment_retasking_enabled") else 0.0 for row in subset]
            ),
            "dynamic_public_route_workload_segment_retasking_enabled_rate": _finite_mean(
                [
                    1.0 if row.get("dynamic_public_route_workload_segment_retasking_enabled") else 0.0
                    for row in subset
                ]
            ),
            "coverage_curriculum_alpha_mean": _finite_mean(
                [
                    float(row["coverage_curriculum_alpha"])
                    for row in subset
                    if row.get("coverage_curriculum_alpha") is not None
                ]
            ),
            "effective_coverage_curriculum_alpha_mean": _finite_mean(
                [
                    float(row["effective_coverage_curriculum_alpha"])
                    for row in subset
                    if row.get("effective_coverage_curriculum_alpha") is not None
                ]
            ),
            "actor_command_residual_gain_m_mean": _finite_mean(
                [
                    float(row["actor_command_residual_gain_m"])
                    for row in subset
                    if row.get("actor_command_residual_gain_m") is not None
                ]
            ),
            "effective_actor_command_residual_gain_m_mean": _finite_mean(
                [
                    float(row["effective_actor_command_residual_gain_m"])
                    for row in subset
                    if row.get("effective_actor_command_residual_gain_m") is not None
                ]
            ),
            "actor_center_blend_disabled_by_zero_residual_rate": _finite_mean(
                [
                    1.0 if row.get("actor_center_blend_disabled_by_zero_residual") else 0.0
                    for row in subset
                ]
            ),
            "route_level_teacher_active_rate": _finite_mean(
                [1.0 if row.get("route_level_teacher_active") else 0.0 for row in subset]
            ),
            "route_level_teacher_hash_count": len(
                {str(row.get("route_level_teacher_hash")) for row in subset if row.get("route_level_teacher_hash")}
            ),
            "post_confirm_sentinel_reassignment_enabled_rate": _finite_mean(
                [1.0 if row.get("post_confirm_sentinel_reassignment_enabled") else 0.0 for row in subset]
            ),
            "post_confirm_sentinel_coverage_retention_local_enabled_rate": _finite_mean(
                [
                    1.0
                    if row.get("post_confirm_sentinel_coverage_retention_local_enabled")
                    else 0.0
                    for row in subset
                ]
            ),
            "post_confirm_sentinel_coverage_retention_assignment_count_sum": int(
                sum(
                    int(row.get("post_confirm_sentinel_coverage_retention_assignment_count") or 0)
                    for row in subset
                )
            ),
            "post_confirm_sentinel_coverage_retention_fallback_enabled_rate": _finite_mean(
                [
                    1.0
                    if row.get("post_confirm_sentinel_coverage_retention_fallback_enabled")
                    else 0.0
                    for row in subset
                ]
            ),
            "post_confirm_sentinel_coverage_retention_fallback_count_sum": int(
                sum(
                    int(row.get("post_confirm_sentinel_coverage_retention_fallback_count") or 0)
                    for row in subset
                )
            ),
            "post_confirm_sentinel_coverage_retention_max_distance_m_mean": _finite_mean(
                [
                    float(row["post_confirm_sentinel_coverage_retention_max_distance_m"])
                    for row in subset
                    if row.get("post_confirm_sentinel_coverage_retention_max_distance_m")
                    is not None
                ]
            ),
            "post_confirm_sentinel_coverage_retention_min_info_gain_mean": _finite_mean(
                [
                    float(row["post_confirm_sentinel_coverage_retention_min_info_gain"])
                    for row in subset
                    if row.get("post_confirm_sentinel_coverage_retention_min_info_gain")
                    is not None
                ]
            ),
            "post_confirm_sentinel_coverage_retention_sector_weight_mean": _finite_mean(
                [
                    float(row["post_confirm_sentinel_coverage_retention_sector_weight"])
                    for row in subset
                    if row.get("post_confirm_sentinel_coverage_retention_sector_weight")
                    is not None
                ]
            ),
            "post_confirm_sentinel_reassignment_count_sum": int(
                sum(int(row.get("post_confirm_sentinel_reassignment_count") or 0) for row in subset)
            ),
            "post_confirm_preserved_semantic_east_high_tail_queue_count_sum": int(
                sum(
                    int(row.get("post_confirm_preserved_semantic_east_high_tail_queue_count") or 0)
                    for row in subset
                )
            ),
            "post_confirm_preserved_active_semantic_east_high_goal_count_sum": int(
                sum(
                    int(row.get("post_confirm_preserved_active_semantic_east_high_goal_count") or 0)
                    for row in subset
                )
            ),
            "post_confirm_sentinel_route_tail_reservation_enabled_rate": _finite_mean(
                [
                    1.0 if row.get("post_confirm_sentinel_route_tail_reservation_enabled") else 0.0
                    for row in subset
                ]
            ),
            "post_confirm_sentinel_route_tail_reservation_is_soft_rate": _finite_mean(
                [
                    1.0 if row.get("post_confirm_sentinel_route_tail_reservation_is_soft") else 0.0
                    for row in subset
                ]
            ),
            "post_confirm_sentinel_route_tail_reserved_cell_count_sum": int(
                sum(
                    int(row.get("post_confirm_sentinel_route_tail_reserved_cell_count_sum") or 0)
                    for row in subset
                )
            ),
            "post_confirm_sentinel_hard_reserved_cell_count_sum": int(
                sum(
                    int(row.get("post_confirm_sentinel_hard_reserved_cell_count_sum") or 0)
                    for row in subset
                )
            ),
            "post_confirm_sentinel_soft_reserved_cell_count_sum": int(
                sum(
                    int(row.get("post_confirm_sentinel_soft_reserved_cell_count_sum") or 0)
                    for row in subset
                )
            ),
            "post_confirm_sentinel_scoring_reserved_cell_count_sum": int(
                sum(
                    int(row.get("post_confirm_sentinel_scoring_reserved_cell_count_sum") or 0)
                    for row in subset
                )
            ),
            "post_confirm_sentinel_hold_event_count_sum": int(
                sum(int(row.get("post_confirm_sentinel_hold_event_count") or 0) for row in subset)
            ),
            "post_confirm_sentinel_no_regret_public_utility_gate_enabled_rate": _finite_mean(
                [
                    1.0 if row.get("post_confirm_sentinel_no_regret_public_utility_gate_enabled") else 0.0
                    for row in subset
                ]
            ),
            "post_confirm_sentinel_no_regret_fallback_count_sum": int(
                sum(int(row.get("post_confirm_sentinel_no_regret_fallback_count") or 0) for row in subset)
            ),
            "post_confirm_sentinel_no_regret_max_regret_max": (
                max(
                    float(row.get("post_confirm_sentinel_no_regret_max_regret") or 0.0)
                    for row in subset
                )
                if subset
                else 0.0
            ),
            "post_confirm_sentinel_semantic_authority_gate_enabled_rate": _finite_mean(
                [
                    1.0 if row.get("post_confirm_sentinel_semantic_authority_gate_enabled") else 0.0
                    for row in subset
                ]
            ),
            "post_confirm_sentinel_semantic_authority_gate_pass_count_sum": int(
                sum(int(row.get("post_confirm_sentinel_semantic_authority_gate_pass_count") or 0) for row in subset)
            ),
            "post_confirm_sentinel_semantic_authority_override_count_sum": int(
                sum(int(row.get("post_confirm_sentinel_semantic_authority_override_count") or 0) for row in subset)
            ),
            "post_confirm_sentinel_semantic_authority_budget_block_count_sum": int(
                sum(
                    int(row.get("post_confirm_sentinel_semantic_authority_budget_block_count") or 0)
                    for row in subset
                )
            ),
            "post_confirm_sentinel_semantic_authority_override_used_count_sum": int(
                sum(
                    int(row.get("post_confirm_sentinel_semantic_authority_override_used_count") or 0)
                    for row in subset
                )
            ),
            "route_diversity_ok_rate": _finite_mean([1.0 if row.get("route_diversity_ok") else 0.0 for row in subset]),
            "fair_no_hidden_target_access_rate": _finite_mean(
                [1.0 if row.get("fair_no_hidden_target_access") else 0.0 for row in subset]
            ),
            "team_blackboard_ok_rate": _finite_mean([1.0 if row.get("team_blackboard_ok") else 0.0 for row in subset]),
            "corrected_qd_score": float(sum(best_by_cell.values())) if best_by_cell else 0.0,
            "descriptor_landing_mse_mean": _finite_mean(
                [float(row["descriptor_landing_mse"]) for row in subset if row.get("descriptor_landing_mse") is not None]
            ),
            "requested_descriptor_landing_mse_mean": _finite_mean(
                [
                    float(row["requested_descriptor_landing_mse"])
                    for row in subset
                    if row.get("requested_descriptor_landing_mse") is not None
                ]
            ),
            "actor_input_descriptor_landing_mse_mean": _finite_mean(
                [
                    float(row["actor_input_descriptor_landing_mse"])
                    for row in subset
                    if row.get("actor_input_descriptor_landing_mse") is not None
                ]
            ),
            "hard_contact_row_count": sum(
                1 for row in subset if row.get("max_contact_force_n") is not None and float(row["max_contact_force_n"]) > 0.20
            ),
            "contact_force_logged_rate": _finite_mean(
                [1.0 if row.get("contact_force_logged") else 0.0 for row in subset]
            ),
            "out_of_bounds_logged_rate": _finite_mean(
                [1.0 if row.get("out_of_bounds_logged") else 0.0 for row in subset]
            ),
            "trajectory_segment_collision_logged_rate": _finite_mean(
                [1.0 if row.get("trajectory_segment_collision_logged") else 0.0 for row in subset]
            ),
            "trajectory_guard_enabled_rate": _finite_mean(
                [1.0 if row.get("trajectory_guard_enabled") else 0.0 for row in subset]
            ),
            "trajectory_guard_intervention_count_sum": int(
                sum(int(row.get("trajectory_guard_intervention_count") or 0) for row in subset)
            ),
            "out_of_bounds_count_sum": int(sum(int(row.get("out_of_bounds_count") or 0) for row in subset)),
            "trajectory_segment_collision_count_sum": int(
                sum(int(row.get("trajectory_segment_collision_count") or 0) for row in subset)
            ),
        }
    proposed = summary["proposed_descriptor_conditioned_qd_rl"]
    no_desc = summary["proposed_no_desc"]
    shuffled = summary["proposed_shuffled_desc"]
    racer_fuel = summary["racer_fuel_coverage_baseline"]
    frontier = summary["frontier_utility_baseline"]
    non_qd_cell_counts = [
        summary["racer_fuel_coverage_baseline"]["archive_cell_count"],
        summary["frontier_utility_baseline"]["archive_cell_count"],
        summary["nearest_frontier_baseline"]["archive_cell_count"],
        summary["random_frontier_same_sensor_budget"]["archive_cell_count"],
        summary["hover_no_search"]["archive_cell_count"],
    ]
    full_matrix_complete = (
        bool(canonical_full_matrix_selected)
        and int(expected_row_count) == int(CANONICAL_EXPECTED_FULL_ROW_COUNT)
        and len(rows) == int(CANONICAL_EXPECTED_FULL_ROW_COUNT)
    )
    all_rows_executed = bool(rows) and all(row.get("row_execution_ok") for row in rows)
    proposed_rows = [row for row in rows if row.get("method") == "proposed_descriptor_conditioned_qd_rl"]
    no_desc_rows = [row for row in rows if row.get("method") == "proposed_no_desc"]
    shuffled_rows = [row for row in rows if row.get("method") == "proposed_shuffled_desc"]
    search_rows = [row for row in rows if row.get("method") in SEARCH_DIVERSITY_METHODS]
    fair_rows = [row for row in rows if row.get("method") != ORACLE_METHOD]
    safety_flattening_hash_fields = (
        "actor_raw_route_hash",
        "public_route_planner_hash",
        "pre_safety_command_hash",
        "post_safety_command_hash",
        "executed_trajectory_hash",
    )
    proposed_quality_competitive = (
        (proposed["targets_found_mean"] or 0.0) >= (frontier["targets_found_mean"] or 0.0) - 1.0
        or (
            proposed["time_to_first_target_s_mean"] is not None
            and frontier["time_to_first_target_s_mean"] is not None
            and float(proposed["time_to_first_target_s_mean"]) <= 1.20 * float(frontier["time_to_first_target_s_mean"])
        )
    )
    proposed_quality_competitive_with_racer_fuel = (
        (proposed["targets_found_mean"] or 0.0) >= (racer_fuel["targets_found_mean"] or 0.0) - 1.0
        or (
            proposed["time_to_first_target_s_mean"] is not None
            and racer_fuel["time_to_first_target_s_mean"] is not None
            and float(proposed["time_to_first_target_s_mean"])
            <= 1.20 * float(racer_fuel["time_to_first_target_s_mean"])
        )
        or proposed["corrected_qd_score"] >= 0.98 * racer_fuel["corrected_qd_score"]
    )

    def _paired_route_hash_differs(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> bool:
        if not left or not right:
            return False
        right_by_key = {
            (int(row.get("seed", -1)), int(row.get("repeat", -1))): row
            for row in right
            if row.get("team_route_sequence_hash")
        }
        checked = 0
        for row in left:
            key = (int(row.get("seed", -1)), int(row.get("repeat", -1)))
            other = right_by_key.get(key)
            if other is None or not row.get("team_route_sequence_hash"):
                continue
            checked += 1
            if str(row.get("team_route_sequence_hash")) == str(other.get("team_route_sequence_hash")):
                return False
        return checked > 0

    def _paired_route_hash_collapses(
        proposed_subset: list[dict[str, Any]],
        ablation_subset: list[dict[str, Any]],
        *,
        ablation_label: str,
    ) -> list[dict[str, Any]]:
        proposed_by_key = {
            (int(row.get("seed", -1)), int(row.get("repeat", -1))): row
            for row in proposed_subset
        }
        collapses: list[dict[str, Any]] = []
        for ablation_row in ablation_subset:
            key = (int(ablation_row.get("seed", -1)), int(ablation_row.get("repeat", -1)))
            proposed_row = proposed_by_key.get(key)
            if proposed_row is None:
                continue
            proposed_route_hash = str(proposed_row.get("team_route_sequence_hash") or "")
            ablation_route_hash = str(ablation_row.get("team_route_sequence_hash") or "")
            proposed_trajectory_hash = str(proposed_row.get("executed_trajectory_hash") or "")
            ablation_trajectory_hash = str(ablation_row.get("executed_trajectory_hash") or "")
            route_hash_collapsed = bool(proposed_route_hash and proposed_route_hash == ablation_route_hash)
            trajectory_hash_collapsed = bool(
                proposed_trajectory_hash and proposed_trajectory_hash == ablation_trajectory_hash
            )
            if not route_hash_collapsed and not trajectory_hash_collapsed:
                continue
            collapses.append(
                {
                    "seed": int(key[0]),
                    "repeat": int(key[1]),
                    "ablation": str(ablation_label),
                    "reason": f"{ablation_label}_same_route_or_trajectory_hash",
                    "same_team_route_sequence_hash": bool(route_hash_collapsed),
                    "same_executed_trajectory_hash": bool(trajectory_hash_collapsed),
                    "team_route_sequence_hash": proposed_route_hash or None,
                    "executed_trajectory_hash": proposed_trajectory_hash or None,
                }
            )
        return collapses

    def _paired_ablation_route_hash_collapses(
        reference_subset: list[dict[str, Any]],
        candidate_subset: list[dict[str, Any]],
        *,
        reference_label: str,
        candidate_label: str,
    ) -> list[dict[str, Any]]:
        reference_by_key = {
            (int(row.get("seed", -1)), int(row.get("repeat", -1))): row
            for row in reference_subset
        }
        collapses: list[dict[str, Any]] = []
        for candidate_row in candidate_subset:
            key = (int(candidate_row.get("seed", -1)), int(candidate_row.get("repeat", -1)))
            reference_row = reference_by_key.get(key)
            if reference_row is None:
                continue
            reference_route_hash = str(reference_row.get("team_route_sequence_hash") or "")
            candidate_route_hash = str(candidate_row.get("team_route_sequence_hash") or "")
            reference_trajectory_hash = str(reference_row.get("executed_trajectory_hash") or "")
            candidate_trajectory_hash = str(candidate_row.get("executed_trajectory_hash") or "")
            route_hash_collapsed = bool(reference_route_hash and reference_route_hash == candidate_route_hash)
            trajectory_hash_collapsed = bool(
                reference_trajectory_hash and reference_trajectory_hash == candidate_trajectory_hash
            )
            if not route_hash_collapsed and not trajectory_hash_collapsed:
                continue
            collapses.append(
                {
                    "seed": int(key[0]),
                    "repeat": int(key[1]),
                    "reference": str(reference_label),
                    "candidate": str(candidate_label),
                    "reason": f"{candidate_label}_same_route_or_trajectory_hash_as_{reference_label}",
                    "same_team_route_sequence_hash": bool(route_hash_collapsed),
                    "same_executed_trajectory_hash": bool(trajectory_hash_collapsed),
                    "team_route_sequence_hash": reference_route_hash or None,
                    "executed_trajectory_hash": reference_trajectory_hash or None,
                }
            )
        return collapses

    def _metric_as_float(row: dict[str, Any], key: str, default: float = 0.0) -> float:
        try:
            value = float(row.get(key, default) or default)
        except (TypeError, ValueError):
            return float(default)
        return value if math.isfinite(value) else float(default)

    def _paired_ablation_reversals(
        proposed_subset: list[dict[str, Any]],
        ablation_subset: list[dict[str, Any]],
        *,
        ablation_label: str,
    ) -> list[dict[str, Any]]:
        """Return paired seeds where an ablation beats proposed.

        This is a paper-blocking counterexample gate, not a convenience metric.
        Completion dominates found-count, which dominates corrected QD score.
        """

        proposed_by_key = {
            (int(row.get("seed", -1)), int(row.get("repeat", -1))): row
            for row in proposed_subset
        }
        reversals: list[dict[str, Any]] = []
        for ablation_row in ablation_subset:
            key = (int(ablation_row.get("seed", -1)), int(ablation_row.get("repeat", -1)))
            proposed_row = proposed_by_key.get(key)
            if proposed_row is None:
                continue
            proposed_confirmed = _metric_as_float(proposed_row, "targets_confirmed")
            ablation_confirmed = _metric_as_float(ablation_row, "targets_confirmed")
            proposed_found = _metric_as_float(proposed_row, "targets_found")
            ablation_found = _metric_as_float(ablation_row, "targets_found")
            proposed_qd = _metric_as_float(proposed_row, "corrected_qd_score", _metric_as_float(proposed_row, "quality"))
            ablation_qd = _metric_as_float(
                ablation_row,
                "corrected_qd_score",
                _metric_as_float(ablation_row, "quality"),
            )
            reason = None
            if ablation_confirmed > proposed_confirmed:
                reason = f"{ablation_label}_confirmed_more_targets"
            elif ablation_confirmed == proposed_confirmed and ablation_found > proposed_found:
                reason = f"{ablation_label}_found_more_targets"
            elif (
                ablation_confirmed == proposed_confirmed
                and ablation_found == proposed_found
                and ablation_qd > proposed_qd
            ):
                reason = f"{ablation_label}_qd_higher_after_found_confirm_tie"
            if reason is None:
                continue
            reversals.append(
                {
                    "seed": int(key[0]),
                    "repeat": int(key[1]),
                    "ablation": str(ablation_label),
                    "reason": str(reason),
                    "proposed_targets_confirmed": float(proposed_confirmed),
                    "ablation_targets_confirmed": float(ablation_confirmed),
                    "proposed_targets_found": float(proposed_found),
                    "ablation_targets_found": float(ablation_found),
                    "proposed_corrected_qd_score": float(proposed_qd),
                    "ablation_corrected_qd_score": float(ablation_qd),
                }
            )
        return reversals

    no_desc_reversals = _paired_ablation_reversals(
        proposed_rows,
        no_desc_rows,
        ablation_label="no_desc",
    )
    shuffled_reversals = _paired_ablation_reversals(
        proposed_rows,
        shuffled_rows,
        ablation_label="shuffled_desc",
    )
    no_desc_route_collapses = _paired_route_hash_collapses(
        proposed_rows,
        no_desc_rows,
        ablation_label="no_desc",
    )
    shuffled_route_collapses = _paired_route_hash_collapses(
        proposed_rows,
        shuffled_rows,
        ablation_label="shuffled_desc",
    )
    shuffled_no_desc_route_collapses = _paired_ablation_route_hash_collapses(
        no_desc_rows,
        shuffled_rows,
        reference_label="no_desc",
        candidate_label="shuffled_desc",
    )
    paired_no_desc_comparison_count = len(
        {
            (int(row.get("seed", -1)), int(row.get("repeat", -1)))
            for row in proposed_rows
        }
        & {
            (int(row.get("seed", -1)), int(row.get("repeat", -1)))
            for row in no_desc_rows
        }
    )
    paired_shuffled_comparison_count = len(
        {
            (int(row.get("seed", -1)), int(row.get("repeat", -1)))
            for row in proposed_rows
        }
        & {
            (int(row.get("seed", -1)), int(row.get("repeat", -1)))
            for row in shuffled_rows
        }
    )

    requested_mse_diagnostic_checks = {
        "proposed_requested_descriptor_landing_mse_beats_no_desc": (
            proposed["requested_descriptor_landing_mse_mean"] is not None
            and no_desc["requested_descriptor_landing_mse_mean"] is not None
            and float(proposed["requested_descriptor_landing_mse_mean"])
            < float(no_desc["requested_descriptor_landing_mse_mean"])
        ),
        "proposed_requested_descriptor_landing_mse_beats_shuffled": (
            proposed["requested_descriptor_landing_mse_mean"] is not None
            and shuffled["requested_descriptor_landing_mse_mean"] is not None
            and float(proposed["requested_descriptor_landing_mse_mean"])
            < float(shuffled["requested_descriptor_landing_mse_mean"])
        ),
    }

    def _dynamic_descriptor_residual_active(row: dict[str, Any]) -> bool:
        if not bool(row.get("dynamic_public_route_reseed_enabled")):
            return True
        return (
            bool(row.get("dynamic_public_route_descriptor_residual_enabled"))
            and _metric_as_float(row, "dynamic_public_route_descriptor_residual_scale") > 1.0e-8
            and _metric_as_float(row, "dynamic_public_route_descriptor_effective_l1") > 1.0e-8
        )

    def _dynamic_descriptor_residual_zero(row: dict[str, Any]) -> bool:
        return (
            not bool(row.get("dynamic_public_route_descriptor_residual_enabled"))
            and _metric_as_float(row, "dynamic_public_route_descriptor_residual_scale") <= 1.0e-8
            and _metric_as_float(row, "dynamic_public_route_descriptor_effective_l1") <= 1.0e-8
        )

    gate_checks = {
        "full_matrix_row_count_expected": full_matrix_complete,
        "canonical_full_matrix_selected": bool(canonical_full_matrix_selected),
        "all_rows_executed": all_rows_executed,
        "all_rows_agent_count_8": all(int(row.get("agent_count", 0)) == 8 for row in rows),
        "no_row_timeouts_or_process_failures": all(int(row.get("returncode", 1)) == 0 for row in rows),
        "oracle_marked_upper_bound": all(
            bool(row.get("oracle_upper_bound")) == (row.get("method") == ORACLE_METHOD)
            for row in rows
        ),
        "fair_rows_no_target_coordinate_access": bool(fair_rows)
        and all(bool(row.get("fair_no_hidden_target_access")) for row in fair_rows),
        "search_rows_route_diversity_ok": bool(search_rows)
        and all(bool(row.get("route_diversity_ok")) for row in search_rows),
        "all_proposed_rows_confirm_all_targets": bool(proposed_rows)
        and all(bool(row.get("success_all_targets_confirmed")) for row in proposed_rows),
        "all_proposed_rows_task_success": bool(proposed_rows)
        and all(bool(row.get("row_task_success")) for row in proposed_rows),
        "fair_rows_pre_post_safety_hashes_present": bool(fair_rows)
        and all(
            all(row.get(field) for field in safety_flattening_hash_fields)
            for row in fair_rows
        ),
        "all_proposed_rows_team_blackboard_ok": bool(proposed_rows)
        and all(bool(row.get("team_blackboard_ok")) for row in proposed_rows),
        "all_proposed_rows_descriptor_route_coupling_active": bool(proposed_rows)
        and all(bool(row.get("descriptor_route_coupling_active")) for row in proposed_rows),
        "all_proposed_rows_descriptor_route_coupling_target_free": bool(proposed_rows)
        and all(not bool(row.get("descriptor_route_coupling_target_coordinates_used")) for row in proposed_rows),
        "fair_rows_descriptor_workload_segment_target_free": (
            not any(bool(row.get("descriptor_workload_segment_retasking_enabled")) for row in fair_rows)
            or all(
                not bool(row.get("descriptor_workload_segment_target_coordinates_used"))
                for row in fair_rows
                if bool(row.get("descriptor_workload_segment_retasking_enabled"))
            )
        ),
        "all_proposed_rows_descriptor_utility_route_bias_active_if_enabled": (
            not any(bool(row.get("descriptor_utility_route_bias_enabled")) for row in proposed_rows)
            or all(bool(row.get("descriptor_utility_route_bias_active")) for row in proposed_rows)
        ),
        "all_proposed_rows_descriptor_utility_route_bias_target_free": bool(proposed_rows)
        and all(not bool(row.get("descriptor_utility_route_target_coordinates_used")) for row in proposed_rows),
        "all_proposed_rows_descriptor_sector_route_balance_active_if_enabled": (
            not any(bool(row.get("descriptor_sector_route_balance_enabled")) for row in proposed_rows)
            or all(bool(row.get("descriptor_sector_route_balance_active")) for row in proposed_rows)
        ),
        "all_proposed_rows_descriptor_sector_route_balance_target_free": bool(proposed_rows)
        and all(not bool(row.get("descriptor_sector_route_target_coordinates_used")) for row in proposed_rows),
        "all_proposed_rows_actor_frontier_route_starts_active_if_enabled": (
            not any(bool(row.get("actor_frontier_route_starts_enabled")) for row in proposed_rows)
            or all(bool(row.get("actor_frontier_route_starts_active")) for row in proposed_rows)
        ),
        "all_proposed_rows_actor_frontier_route_starts_target_free": bool(proposed_rows)
        and all(not bool(row.get("actor_frontier_route_starts_target_coordinates_used")) for row in proposed_rows),
        "all_proposed_rows_t32_descriptor_cell_ranker_route_starts_active_if_enabled": (
            not any(bool(row.get("t32_descriptor_cell_ranker_route_starts_enabled")) for row in proposed_rows)
            or all(
                bool(row.get("t32_descriptor_cell_ranker_route_starts_active"))
                for row in proposed_rows
                if bool(row.get("t32_descriptor_cell_ranker_route_starts_enabled"))
            )
        ),
        "all_proposed_rows_t32_descriptor_cell_ranker_target_free": (
            not any(bool(row.get("t32_descriptor_cell_ranker_route_starts_enabled")) for row in proposed_rows)
            or all(
                not bool(row.get("t32_descriptor_cell_ranker_target_coordinates_used"))
                for row in proposed_rows
                if bool(row.get("t32_descriptor_cell_ranker_route_starts_enabled"))
            )
        ),
        "all_proposed_rows_t32_descriptor_override_ranker_route_starts_active_if_enabled": (
            not any(bool(row.get("t32_descriptor_override_ranker_route_starts_enabled")) for row in proposed_rows)
            or all(
                bool(row.get("t32_descriptor_override_ranker_route_starts_active"))
                for row in proposed_rows
                if bool(row.get("t32_descriptor_override_ranker_route_starts_enabled"))
            )
        ),
        "all_proposed_rows_t32_descriptor_override_ranker_target_free": (
            not any(bool(row.get("t32_descriptor_override_ranker_route_starts_enabled")) for row in proposed_rows)
            or all(
                not bool(row.get("t32_descriptor_override_ranker_target_coordinates_used"))
                for row in proposed_rows
                if bool(row.get("t32_descriptor_override_ranker_route_starts_enabled"))
            )
        ),
        "all_proposed_rows_route_level_teacher_active_if_enabled": (
            not any(bool(row.get("route_level_teacher_enabled")) for row in proposed_rows)
            or all(bool(row.get("route_level_teacher_active")) for row in proposed_rows)
        ),
        "all_proposed_rows_route_level_teacher_target_free": bool(proposed_rows)
        and all(
            not bool(row.get("route_level_teacher_target_coordinates_used"))
            and not bool(row.get("route_level_teacher_hidden_manifest_used"))
            for row in proposed_rows
        ),
        "all_proposed_rows_dynamic_reseed_target_free": bool(proposed_rows)
        and all(not bool(row.get("dynamic_public_route_reseed_target_coordinates_used")) for row in proposed_rows),
        "all_proposed_rows_dynamic_semantic_volume_debt_target_free": bool(proposed_rows)
        and all(
            not bool(row.get("dynamic_public_route_semantic_volume_debt_target_coordinates_used"))
            for row in proposed_rows
        ),
        "all_proposed_rows_dynamic_coverage_retention_target_free": bool(proposed_rows)
        and all(
            not bool(row.get("dynamic_public_route_coverage_retention_target_coordinates_used"))
            for row in proposed_rows
        ),
        "all_proposed_rows_dynamic_descriptor_residual_active_if_reseed_enabled": bool(proposed_rows)
        and all(_dynamic_descriptor_residual_active(row) for row in proposed_rows),
        "all_no_desc_rows_dynamic_descriptor_residual_zero": (
            not no_desc_rows or all(_dynamic_descriptor_residual_zero(row) for row in no_desc_rows)
        ),
        "all_shuffled_rows_dynamic_descriptor_residual_active_if_reseed_enabled": (
            not shuffled_rows or all(_dynamic_descriptor_residual_active(row) for row in shuffled_rows)
        ),
        "all_proposed_rows_post_confirm_sentinel_target_free": bool(proposed_rows)
        and all(not bool(row.get("post_confirm_sentinel_target_coordinates_used")) for row in proposed_rows),
        "fair_rows_post_confirm_sentinel_target_free": (
            not any(bool(row.get("post_confirm_sentinel_reassignment_enabled")) for row in fair_rows)
            or all(
                not bool(row.get("post_confirm_sentinel_target_coordinates_used"))
                for row in fair_rows
                if bool(row.get("post_confirm_sentinel_reassignment_enabled"))
            )
        ),
        "proposed_route_hash_differs_from_no_desc": _paired_route_hash_differs(proposed_rows, no_desc_rows),
        "proposed_route_hash_differs_from_shuffled": _paired_route_hash_differs(proposed_rows, shuffled_rows),
        "no_paired_no_desc_route_hash_collapse": not no_desc_route_collapses,
        "no_paired_shuffled_desc_route_hash_collapse": not shuffled_route_collapses,
        "no_paired_shuffled_desc_no_desc_route_hash_collapse": (
            not shuffled_no_desc_route_collapses
        ),
        "no_paired_no_desc_reversal": bool(paired_no_desc_comparison_count == 0 or not no_desc_reversals),
        "no_paired_shuffled_desc_reversal": bool(
            paired_shuffled_comparison_count == 0 or not shuffled_reversals
        ),
        "proposed_corrected_qd_score_beats_no_desc": proposed["corrected_qd_score"] > no_desc["corrected_qd_score"],
        "proposed_corrected_qd_score_beats_shuffled": proposed["corrected_qd_score"] > shuffled["corrected_qd_score"],
        "proposed_actor_input_descriptor_landing_mse_finite": (
            proposed["actor_input_descriptor_landing_mse_mean"] is not None
        ),
        "proposed_archive_cell_count_ge_non_qd": proposed["archive_cell_count"] >= max(non_qd_cell_counts or [0]),
        "proposed_quality_competitive_with_frontier_utility": proposed_quality_competitive,
        "proposed_quality_competitive_with_racer_fuel_coverage": proposed_quality_competitive_with_racer_fuel,
        "no_hard_contact_failures": all((row.get("max_contact_force_n") is None or float(row["max_contact_force_n"]) <= 0.20) for row in rows),
        "all_rows_contact_force_logged": bool(rows) and all(bool(row.get("contact_force_logged")) for row in rows),
        "all_rows_out_of_bounds_logged": bool(rows) and all(bool(row.get("out_of_bounds_logged")) for row in rows),
        "all_rows_trajectory_segment_collision_logged": bool(rows)
        and all(bool(row.get("trajectory_segment_collision_logged")) for row in rows),
        "all_rows_trajectory_guard_enabled": bool(rows)
        and all(bool(row.get("trajectory_guard_enabled")) for row in rows),
        "no_out_of_bounds_rows": bool(rows)
        and all(bool(row.get("out_of_bounds_logged")) and int(row.get("out_of_bounds_count") or 0) == 0 for row in rows),
        "no_trajectory_segment_collisions": bool(rows)
        and all(
            bool(row.get("trajectory_segment_collision_logged"))
            and int(row.get("trajectory_segment_collision_count") or 0) == 0
            for row in rows
        ),
    }
    legacy_internal_pass = all(gate_checks.values()) and full_matrix_complete
    formal_pass = False
    if legacy_internal_pass:
        gate_status = "legacy_diagnostic_complete_paper_blocked"
    elif not all_rows_executed:
        gate_status = "fail_row_execution"
    elif no_desc_reversals:
        gate_status = "fail_no_desc_reversal"
    elif shuffled_reversals:
        gate_status = "fail_shuffled_desc_reversal"
    elif no_desc_route_collapses or shuffled_route_collapses or shuffled_no_desc_route_collapses:
        gate_status = "fail_descriptor_no_effect"
    else:
        gate_status = "diagnostic_pass_paper_blocked"
    return {
        "summary_by_method": summary,
        "gate_checks": gate_checks,
        "diagnostic_checks": requested_mse_diagnostic_checks,
        "paired_no_desc_comparison_count": int(paired_no_desc_comparison_count),
        "paired_shuffled_comparison_count": int(paired_shuffled_comparison_count),
        "no_desc_reversal_counterexamples": no_desc_reversals,
        "shuffled_desc_reversal_counterexamples": shuffled_reversals,
        "no_desc_route_hash_collapse_counterexamples": no_desc_route_collapses,
        "shuffled_desc_route_hash_collapse_counterexamples": shuffled_route_collapses,
        "shuffled_desc_no_desc_route_hash_collapse_counterexamples": (
            shuffled_no_desc_route_collapses
        ),
        "descriptor_landing_mse_claim_boundary": (
            "requested_descriptor_landing_mse is diagnostic only for this matrix. "
            "No-desc and shuffled rows intentionally receive different actor_input_descriptor values, "
            "so comparing their requested-descriptor MSE as a superiority gate is invalid."
        ),
        "runner_authority_scope": RUNNER_AUTHORITY_SCOPE,
        "legacy_internal_gate_pass": bool(legacy_internal_pass),
        "current_formal_protocol_compatible": False,
        "paper_main_table_permission": bool(formal_pass),
        "gate_status": gate_status,
    }


def run_matrix(args: argparse.Namespace) -> dict[str, Any]:
    if not bool(getattr(args, "allow_legacy_diagnostic_runner", False)):
        raise RuntimeError(
            "This E9 runner is legacy diagnostic only and is not compatible with the "
            "current factorial formal protocol. Reproduction requires the explicit "
            "--allow-legacy-diagnostic-runner opt-in; its outputs can never enter a "
            "paper main table."
        )
    if bool(args.enable_t32_candidate_action_actor_route_starts):
        forbidden_candidate_mode_flags = {
            "--enable-descriptor-utility-route-bias": bool(args.enable_descriptor_utility_route_bias),
            "--enable-descriptor-sector-route-balance": bool(args.enable_descriptor_sector_route_balance),
            "--enable-t32-descriptor-cell-ranker-route-starts": bool(
                args.enable_t32_descriptor_cell_ranker_route_starts
            ),
            "--enable-t32-descriptor-override-ranker-route-starts": bool(
                args.enable_t32_descriptor_override_ranker_route_starts
            ),
            "--enable-actor-frontier-route-starts": bool(args.enable_actor_frontier_route_starts),
            "--enable-route-level-teacher": bool(args.enable_route_level_teacher),
            "--enable-dynamic-public-route-reseed": bool(args.enable_dynamic_public_route_reseed),
            "--enable-post-confirm-sentinel-reassignment": bool(args.enable_post_confirm_sentinel_reassignment),
        }
        enabled_forbidden = [flag for flag, value in forbidden_candidate_mode_flags.items() if value]
        if enabled_forbidden:
            raise ValueError(
                "Candidate-action Phase03 mode forbids legacy direct high-level authority flags: "
                + ", ".join(enabled_forbidden)
            )
        if not bool(args.enable_proposed_neutral_public_sweep_base):
            raise ValueError(
                "Candidate-action Phase03 mode requires --enable-proposed-neutral-public-sweep-base"
            )
        if str(args.t32_candidate_action_selector) == "actor_on" and not str(
            args.t32_candidate_actor_checkpoint
        ).strip():
            raise ValueError("--t32-candidate-action-selector actor_on requires --t32-candidate-actor-checkpoint")
        if str(args.t32_candidate_action_runtime_selector or "").strip() == "actor_on" and not str(
            args.t32_candidate_actor_checkpoint
        ).strip():
            raise ValueError("--t32-candidate-action-runtime-selector actor_on requires --t32-candidate-actor-checkpoint")
        if (
            str(args.t32_candidate_action_selector) == "forced"
            and not str(args.t32_forced_candidate_action_id).strip()
            and int(args.t32_forced_candidate_action_index) < 0
        ):
            raise ValueError(
                "--t32-candidate-action-selector forced requires --t32-forced-candidate-action-id or --t32-forced-candidate-action-index"
            )
        if (
            str(args.t32_candidate_action_runtime_selector or "").strip() == "forced"
            and not str(args.t32_forced_candidate_action_id).strip()
            and int(args.t32_forced_candidate_action_index) < 0
        ):
            raise ValueError(
                "--t32-candidate-action-runtime-selector forced requires --t32-forced-candidate-action-id or --t32-forced-candidate-action-index"
            )
    elif bool(args.enable_t32_candidate_action_actor_runtime_retask):
        raise ValueError(
            "--enable-t32-candidate-action-actor-runtime-retask requires "
            "--enable-t32-candidate-action-actor-route-starts"
        )
    if bool(args.enable_t32_candidate_action_actor_post_confirm):
        post_confirm_selector = str(
            args.t32_candidate_action_post_confirm_selector
            or args.t32_candidate_action_runtime_selector
            or args.t32_candidate_action_selector
        )
        if post_confirm_selector == "actor_on":
            if not str(args.t32_candidate_actor_checkpoint).strip():
                raise ValueError(
                    "post-confirm actor_on requires --t32-candidate-actor-checkpoint"
                )
            if not str(args.t32_candidate_action_post_confirm_eligibility_artifact).strip():
                raise ValueError(
                    "post-confirm actor_on requires "
                    "--t32-candidate-action-post-confirm-eligibility-artifact"
                )
        if (
            post_confirm_selector == "forced"
            and not str(args.t32_forced_candidate_action_id).strip()
            and int(args.t32_forced_candidate_action_index) < 0
        ):
            raise ValueError(
                "post-confirm forced requires --t32-forced-candidate-action-id or "
                "--t32-forced-candidate-action-index"
            )
    if bool(args.enable_t32_descriptor_cell_ranker_route_starts) and bool(
        args.enable_t32_descriptor_override_ranker_route_starts
    ):
        raise ValueError("Enable only one T32 route-start ranker path: cell-ranker or override-ranker")
    if bool(args.enable_t32_descriptor_cell_ranker_route_starts) and not str(
        args.t32_descriptor_cell_ranker_checkpoint
    ).strip():
        raise ValueError("--enable-t32-descriptor-cell-ranker-route-starts requires a checkpoint")
    if bool(args.enable_t32_descriptor_override_ranker_route_starts) and not str(
        args.t32_descriptor_override_ranker_checkpoint
    ).strip():
        raise ValueError("--enable-t32-descriptor-override-ranker-route-starts requires a checkpoint")
    run_started_at_utc = _utc_now_iso()
    run_started_perf = time.perf_counter()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    full_planned_rows = _all_planned_rows(args)
    rows_to_run = _planned_rows(args)
    expected_row_count = len(full_planned_rows)
    canonical_full_matrix_selected = (
        [str(value) for value in args.methods] == METHODS
        and [int(value) for value in args.seeds] == DEFAULT_SEEDS
        and [int(value) for value in args.repeats] == DEFAULT_REPEATS
    )
    target_root_arg = str(getattr(args, "target_manifest_root", "") or "").strip()
    target_count_arg = int(getattr(args, "target_count", 0) or 0)
    row_specific_target_manifests_enabled = bool(target_root_arg and target_count_arg > 0)
    target_density_preflight_metadata = _validate_target_density_preflight(args)
    base_public_manifest = str(Path(args.public_manifest).resolve())
    base_hidden_manifest = str(Path(args.hidden_manifest).resolve())
    target_run_metadata = {
        "target_manifest_root": str(Path(target_root_arg).resolve()) if target_root_arg else "",
        "target_count": int(target_count_arg),
        "target_density_manifolds_enabled": bool(row_specific_target_manifests_enabled),
        "row_specific_target_manifests_enabled": bool(row_specific_target_manifests_enabled),
        "public_manifest": "" if row_specific_target_manifests_enabled else base_public_manifest,
        "hidden_manifest": "" if row_specific_target_manifests_enabled else base_hidden_manifest,
        "base_public_manifest": base_public_manifest,
        "base_hidden_manifest": base_hidden_manifest,
        **target_density_preflight_metadata,
    }
    planned_commands: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    _write_matrix_status(
        output_dir,
        {
            "schema": "s4_s5_e9_matrix_run_status_v1",
            "run_state": "dry_run_planning" if bool(args.dry_run) else "running",
            "run_started_at_utc": run_started_at_utc,
            "planned_row_count": len(rows_to_run),
            "full_planned_row_count": len(full_planned_rows),
            "selected_row_result_count": 0,
            "aggregate_only": bool(args.aggregate_only),
            "dry_run": bool(args.dry_run),
            **target_run_metadata,
            "current_row": None,
        },
    )

    for row in rows_to_run:
        row_dir = _row_dir(output_dir, row)
        command = _live_command(args, row, row_dir)
        planned_commands.append({**row, "output_dir": str(row_dir), "command": command})
        if bool(args.resume_existing):
            existing_summary = _load_existing_row_summary(row, row_dir, command)
            if existing_summary is not None:
                selected_rows.append(existing_summary)
                _write_json(row_dir / "row_summary.json", existing_summary)
                continue
        if bool(args.aggregate_only):
            existing_summary = _load_existing_row_summary(row, row_dir, command)
            if existing_summary is not None:
                selected_rows.append(existing_summary)
            continue
        if bool(args.dry_run):
            continue
        row_dir.mkdir(parents=True, exist_ok=True)
        process_log = row_dir / "isaaclab_process.log"
        completed_returncode = 1
        row_started_at_utc = _utc_now_iso()
        row_started_perf = time.perf_counter()
        _write_matrix_status(
            output_dir,
            {
                "schema": "s4_s5_e9_matrix_run_status_v1",
                "run_state": "running_row",
                "run_started_at_utc": run_started_at_utc,
                "elapsed_wall_time_sec": round(time.perf_counter() - run_started_perf, 3),
                "planned_row_count": len(rows_to_run),
                "full_planned_row_count": len(full_planned_rows),
                "selected_row_result_count": len(selected_rows),
                "aggregate_only": bool(args.aggregate_only),
                "dry_run": bool(args.dry_run),
                **target_run_metadata,
                "current_row": {
                    "row_index": int(row["row_index"]),
                    "method": str(row["method"]),
                    "seed": int(row["seed"]),
                    "repeat": int(row["repeat"]),
                    "output_dir": str(row_dir),
                    "started_at_utc": row_started_at_utc,
                },
            },
        )
        with process_log.open("w", encoding="utf-8") as stream:
            try:
                completed_returncode = _run_row_command_with_tree_timeout(
                    command,
                    cwd=ROOT,
                    stream=stream,
                    timeout_sec=int(args.row_timeout_sec),
                )
            except Exception as exc:  # pragma: no cover - defensive long-matrix logging.
                completed_returncode = -1
                stream.write(f"\nE9 row launcher failed: {exc!r}\n")
        summary = _summarize_gate(row, row_dir, completed_returncode, command)
        summary["row_started_at_utc"] = row_started_at_utc
        summary["row_completed_at_utc"] = _utc_now_iso()
        summary["row_wall_time_sec"] = round(time.perf_counter() - row_started_perf, 3)
        if completed_returncode == -9:
            summary["row_timeout_sec"] = int(args.row_timeout_sec)
        summary["process_log"] = str(process_log)
        selected_rows.append(summary)
        _write_json(row_dir / "row_summary.json", summary)
        _write_matrix_status(
            output_dir,
            {
                "schema": "s4_s5_e9_matrix_run_status_v1",
                "run_state": "row_completed",
                "run_started_at_utc": run_started_at_utc,
                "elapsed_wall_time_sec": round(time.perf_counter() - run_started_perf, 3),
                "planned_row_count": len(rows_to_run),
                "full_planned_row_count": len(full_planned_rows),
                "selected_row_result_count": len(selected_rows),
                "aggregate_only": bool(args.aggregate_only),
                "dry_run": bool(args.dry_run),
                **target_run_metadata,
                "last_completed_row": {
                    "row_index": int(row["row_index"]),
                    "method": str(row["method"]),
                    "seed": int(row["seed"]),
                    "repeat": int(row["repeat"]),
                    "output_dir": str(row_dir),
                    "returncode": int(completed_returncode),
                    "row_execution_ok": bool(summary.get("row_execution_ok")),
                    "row_wall_time_sec": float(summary["row_wall_time_sec"]),
                },
                "current_row": None,
            },
        )
        partial_aggregate = _aggregate(
            selected_rows,
            expected_row_count=expected_row_count,
            canonical_full_matrix_selected=canonical_full_matrix_selected,
        )
        partial_gate_status = str(partial_aggregate.get("gate_status") or "")
        if partial_gate_status in {
            "fail_no_desc_reversal",
            "fail_shuffled_desc_reversal",
            "fail_descriptor_no_effect",
        }:
            _write_matrix_status(
                output_dir,
                {
                    "schema": "s4_s5_e9_matrix_run_status_v1",
                    "run_state": "stopped_early_gate_failure",
                    "run_started_at_utc": run_started_at_utc,
                    "elapsed_wall_time_sec": round(time.perf_counter() - run_started_perf, 3),
                    "planned_row_count": len(rows_to_run),
                    "full_planned_row_count": len(full_planned_rows),
                    "selected_row_result_count": len(selected_rows),
                    "aggregate_only": bool(args.aggregate_only),
                    "dry_run": bool(args.dry_run),
                    **target_run_metadata,
                    "gate_status": partial_gate_status,
                    "paper_main_table_permission": False,
                    "current_row": None,
                },
            )
            break

    if bool(args.aggregate_existing) or bool(args.aggregate_only):
        aggregate_rows: list[dict[str, Any]] = []
        for row in full_planned_rows:
            row_dir = _row_dir(output_dir, row)
            command = _live_command(args, row, row_dir)
            existing_summary = _load_existing_row_summary(row, row_dir, command)
            if existing_summary is not None:
                aggregate_rows.append(existing_summary)
    else:
        aggregate_rows = selected_rows

    run_completed_at_utc = _utc_now_iso()
    run_wall_time_sec = round(time.perf_counter() - run_started_perf, 3)
    aggregate = _aggregate(
        aggregate_rows,
        expected_row_count=expected_row_count,
        canonical_full_matrix_selected=canonical_full_matrix_selected,
    ) if aggregate_rows else {
        "summary_by_method": {},
        "gate_checks": {
            "dry_run_only": bool(args.dry_run),
            "no_rows_executed": True,
            "full_matrix_row_count_expected": False,
            "canonical_full_matrix_selected": bool(canonical_full_matrix_selected),
        },
        "paper_main_table_permission": False,
        "gate_status": "dry_run_planned" if bool(args.dry_run) else "no_rows_executed",
    }
    payload = {
        "schema": str(args.schema_name),
        "change_id": str(args.change_id),
        "matrix_scope": str(args.matrix_scope),
        "runner_authority_scope": RUNNER_AUTHORITY_SCOPE,
        "legacy_diagnostic_opt_in": bool(args.allow_legacy_diagnostic_runner),
        "current_formal_protocol_compatible": False,
        "run_state": "completed",
        "run_started_at_utc": run_started_at_utc,
        "run_completed_at_utc": run_completed_at_utc,
        "run_wall_time_sec": float(run_wall_time_sec),
        "dry_run": bool(args.dry_run),
        "resume_existing": bool(args.resume_existing),
        "aggregate_existing": bool(args.aggregate_existing),
        "aggregate_only": bool(args.aggregate_only),
        "expected_full_row_count": int(expected_row_count),
        "canonical_expected_full_row_count": int(CANONICAL_EXPECTED_FULL_ROW_COUNT),
        "canonical_full_matrix_selected": bool(canonical_full_matrix_selected),
        "executed_row_count": len(aggregate_rows),
        "selected_row_result_count": len(selected_rows),
        "full_planned_row_count": len(full_planned_rows),
        "planned_row_count": len(rows_to_run),
        "row_start_index": int(args.row_start_index),
        "row_end_index": int(args.row_end_index),
        "max_rows": int(args.max_rows),
        "seeds": [int(value) for value in args.seeds],
        "repeats": [int(value) for value in args.repeats],
        "methods": [str(value) for value in args.methods],
        **target_run_metadata,
        "canonical_methods": METHODS,
        "canonical_seeds": DEFAULT_SEEDS,
        "canonical_repeats": DEFAULT_REPEATS,
        "e8g_live_gate": str(Path(args.e8g_gate).resolve()),
        "e8j_gate": str(Path(args.e8j_gate).resolve()),
        "rows": aggregate_rows,
        "selected_rows": selected_rows,
        "planned_commands": planned_commands,
        **aggregate,
        "claim_boundary": [
            str(args.claim_boundary_label),
            "This legacy runner cannot grant paper-table permission even when its historical internal checks pass.",
            "A current formal runner must require a frozen JobManifest and the registered scenario/method factorial cells.",
        ],
    }
    _write_json(output_dir / "planned_commands.json", {"planned_commands": planned_commands})
    _write_json(output_dir / "matrix_rows.json", {"rows": aggregate_rows, "selected_rows": selected_rows})
    _write_json(output_dir / "summary_by_method.json", payload.get("summary_by_method", {}))
    _write_json(output_dir / "gate_decision.json", payload)
    _write_matrix_status(
        output_dir,
        {
            "schema": "s4_s5_e9_matrix_run_status_v1",
            "run_state": "completed",
            "run_started_at_utc": run_started_at_utc,
            "run_completed_at_utc": run_completed_at_utc,
            "run_wall_time_sec": float(run_wall_time_sec),
            "gate_status": payload.get("gate_status"),
            "paper_main_table_permission": bool(payload.get("paper_main_table_permission")),
            "planned_row_count": len(rows_to_run),
            "full_planned_row_count": len(full_planned_rows),
            "executed_row_count": len(aggregate_rows),
            "selected_row_result_count": len(selected_rows),
            **target_run_metadata,
            "aggregate_only": bool(args.aggregate_only),
            "dry_run": bool(args.dry_run),
            "current_row": None,
        },
    )
    return payload


def main() -> None:
    args = build_argparser().parse_args()
    payload = run_matrix(args)
    print(
        json.dumps(
            {
                "run_state": payload.get("run_state"),
                "gate_status": payload.get("gate_status"),
                "paper_main_table_permission": payload.get("paper_main_table_permission"),
                "run_wall_time_sec": payload.get("run_wall_time_sec"),
                "dry_run": payload.get("dry_run"),
                "resume_existing": payload.get("resume_existing"),
                "aggregate_existing": payload.get("aggregate_existing"),
                "aggregate_only": payload.get("aggregate_only"),
                "planned_row_count": payload.get("planned_row_count"),
                "executed_row_count": payload.get("executed_row_count"),
                "selected_row_result_count": payload.get("selected_row_result_count"),
                "expected_full_row_count": payload.get("expected_full_row_count"),
                "canonical_expected_full_row_count": payload.get("canonical_expected_full_row_count"),
                "canonical_full_matrix_selected": payload.get("canonical_full_matrix_selected"),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
