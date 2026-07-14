"""Run the C2b-v2 live row with external-collider and visual fail-closed gates.

The historical E8g aggregate ContactSensor is retained as telemetry, but it is
not used as the sole collision predicate because the r7 diagnostic showed that
its >0.20 N peaks had no StaticScene, other-world, robot-collider, or PhysX
contact counterpart.  This runner mounts the three external-counterpart
classes, samples them after every physics step, preserves the 0.20 N threshold,
and applies the visual-safe pre-render guard to every accepted row.

This is a method-neutral execution shell.  It does not rehabilitate frozen C2b,
does not unlock training, and does not turn a micro result into paper evidence.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import traceback
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts"
for _path in (ROOT, SCRIPT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

VISUAL_SAFE_RUNNER = (
    ROOT / "scripts" / "generated" / "run_s4_s5_e8g_live_cf2x_city_policy_visual_safe_v1.py"
)
VISUAL_SAFE_RUNNER_SHA256 = "7cc24d60529a7d74a1fb8e06c39e55323303f193ebcfe2f3f59d43075a01c7c8"
FROZEN_E8G = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
FROZEN_E8G_SHA256 = "c0c2bc5b5fa2eb9e7a44cc326c47a89ea44c288025f46a962b2958c251509dd5"
PREREGISTRATION = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "T32_C2B_V2_PREREGISTRATION_2026-07-11.json"
HARD_CONTACT_THRESHOLD_N = 0.20
MIN_VISUAL_SEPARATION_M = 0.75
SCHEMA = "md_qd_swarm_t32_c2b_v2_external_contact_provenance_v2"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_visual_module() -> Any:
    if _sha256(FROZEN_E8G) != FROZEN_E8G_SHA256:
        raise RuntimeError("frozen E8g runner hash changed")
    if _sha256(VISUAL_SAFE_RUNNER) != VISUAL_SAFE_RUNNER_SHA256:
        raise RuntimeError("visual-safe generated runner hash changed; rebuild and re-preregister")
    spec = importlib.util.spec_from_file_location("t32_c2b_v2_visual_safe_live", VISUAL_SAFE_RUNNER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to import visual-safe runner: {VISUAL_SAFE_RUNNER}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _finite_force(details: Any, key: str) -> float:
    if not isinstance(details, dict):
        return 0.0
    raw = details.get(key)
    if raw is None:
        return 0.0
    value = float(raw)
    return value if math.isfinite(value) and value >= 0.0 else 0.0


from scripts.run_t32_c2b_contact_exact_diagnostic import (  # noqa: E402
    _ExactContactInstrumentedSuite,
)


class _ExternalContactInstrumentedSuite(_ExactContactInstrumentedSuite):
    """Exact diagnostic sensor proxy promoted to the C2b-v2 safety predicate."""

    def __init__(self, base: Any, *, args: Any, output_path: Path, metadata: dict[str, Any]) -> None:
        super().__init__(base, args=args, output_path=output_path, metadata=metadata)
        self._external_maxima_n = {
            "StaticScene": 0.0,
            "other_world": 0.0,
            "robot_collider": 0.0,
        }
        self._aggregate_max_telemetry_n = 0.0

    def update(self, dt: float) -> Any:
        result = super().update(dt)
        pending = self._pending_step or {}
        aggregate = dict(pending.get("aggregate_force_details") or {})
        self._aggregate_max_telemetry_n = max(
            self._aggregate_max_telemetry_n,
            _finite_force(aggregate, "max_net_force_n"),
        )
        self._external_maxima_n["StaticScene"] = max(
            self._external_maxima_n["StaticScene"],
            _finite_force(aggregate.get("static_scene_filter"), "max_filtered_normal_force_n"),
        )
        self._external_maxima_n["other_world"] = max(
            self._external_maxima_n["other_world"],
            _finite_force(aggregate.get("nonstatic_world_filter"), "max_filtered_normal_force_n"),
        )
        self._external_maxima_n["robot_collider"] = max(
            self._external_maxima_n["robot_collider"],
            _finite_force(aggregate.get("robot_collider_filter"), "max_filtered_normal_force_n"),
        )
        return result

    def finalize_external(self, *, core_gate_path: Path) -> dict[str, Any]:
        callback_subscription_mounted = getattr(self, "_subscription", None) is not None
        payload = super().finalize(core_gate_path=core_gate_path)
        inventory = dict(payload.get("collision_inventory") or {})
        recording = dict(payload.get("recording_contract") or {})
        other_paths = list(inventory.get("other_world_collision_prim_paths") or [])
        robot_paths = list(inventory.get("robot_collision_prim_paths") or [])

        mount_checks = {
            "StaticScene": bool(recording.get("filtered_static_scene_contact_sensor"))
            and not bool(recording.get("filtered_static_scene_mount_error")),
            "other_world": (
                not other_paths
                or (
                    bool(recording.get("filtered_nonstatic_world_contact_sensor"))
                    and not bool(recording.get("filtered_nonstatic_world_mount_error"))
                )
            ),
            "robot_collider": bool(robot_paths)
            and bool(recording.get("filtered_robot_collider_contact_sensor"))
            and not bool(recording.get("filtered_robot_collider_mount_error")),
            "physx_contact_callback": callback_subscription_mounted,
            "collision_inventory": not bool(inventory.get("inventory_error")),
        }

        callback_force_max_n = 0.0
        unresolved_robot_callback_count = 0
        external_callback_count = 0
        for record in list(payload.get("records") or []):
            for event in list(record.get("physx_contact_events") or []):
                external_callback_count += 1
                if not bool(event.get("exact_actor_and_collider_paths_from_physx_header")):
                    unresolved_robot_callback_count += 1
                for point in list(event.get("contact_points") or []):
                    callback_force_max_n = max(
                        callback_force_max_n,
                        _finite_force(point, "force_proxy_n"),
                    )

        filtered_max_n = max(self._external_maxima_n.values(), default=0.0)
        authoritative_external_max_n = max(filtered_max_n, callback_force_max_n)
        external_contact_gate_pass = bool(
            all(mount_checks.values())
            and unresolved_robot_callback_count == 0
            and authoritative_external_max_n <= HARD_CONTACT_THRESHOLD_N + 1.0e-12
        )
        payload.update(
            {
                "schema": SCHEMA,
                "created_utc": _utc_now(),
                "c2b_v2_runtime_runner": str(Path(__file__).resolve()),
                "c2b_v2_runtime_runner_sha256": _sha256(Path(__file__).resolve()),
                "visual_safe_parent_runner": str(VISUAL_SAFE_RUNNER),
                "visual_safe_parent_runner_sha256": _sha256(VISUAL_SAFE_RUNNER),
                "frozen_e8g_reference_runner": str(FROZEN_E8G),
                "frozen_e8g_reference_runner_sha256": _sha256(FROZEN_E8G),
                "frozen_e8g_reference_runner_unchanged": _sha256(FROZEN_E8G) == FROZEN_E8G_SHA256,
                "hard_contact_threshold_n": HARD_CONTACT_THRESHOLD_N,
                "threshold_changed": False,
                "sample_every_physics_step": True,
                "external_counterpart_mount_checks": mount_checks,
                "external_counterpart_class_max_force_n": dict(self._external_maxima_n),
                "filtered_external_max_force_n": float(filtered_max_n),
                "physx_external_callback_force_proxy_max_n": float(callback_force_max_n),
                "physx_robot_callback_event_count": int(external_callback_count),
                "unresolved_robot_callback_event_count": int(unresolved_robot_callback_count),
                "authoritative_external_collider_max_force_n": float(authoritative_external_max_n),
                "external_contact_hard_fail": bool(not external_contact_gate_pass),
                "external_contact_gate_pass": external_contact_gate_pass,
                "aggregate_contact_force_max_n_telemetry": float(self._aggregate_max_telemetry_n),
                "aggregate_contact_role": "diagnostic_telemetry_not_collision_predicate",
                "diagnostic_only": False,
                "c2b_v2_execution_evidence": True,
                "frozen_c2b_reinterpreted": False,
                "training_or_oracle_permission": False,
                "paper_main_table_permission": False,
                "claim_boundary": (
                    "This row uses external-collider attribution for C2b-v2 execution safety only. "
                    "It neither changes frozen C2b nor grants C3/C4/C5 permission."
                ),
            }
        )
        _write_json(self._output_path, payload)
        return payload


def _recompute_report_with_external_gate(module: Any, report: dict[str, Any], provenance: dict[str, Any]) -> None:
    external_pass = bool(provenance.get("external_contact_gate_pass"))
    gate_checks = dict(report.get("gate_checks") or {})
    original_contact_check = bool(gate_checks.get("contact_hard_fail_false", False))
    gate_checks["contact_hard_fail_false"] = external_pass
    gate_checks["external_counterpart_mounts_complete"] = all(
        bool(value) for value in dict(provenance.get("external_counterpart_mount_checks") or {}).values()
    )
    gate_checks["external_contact_attribution_resolved"] = int(
        provenance.get("unresolved_robot_callback_event_count", 0) or 0
    ) == 0
    report["aggregate_contact_gate_original_pass"] = original_contact_check
    report["aggregate_contact_force_role"] = "diagnostic_telemetry_not_collision_predicate"
    report["external_contact_provenance_path"] = str(
        Path(str(report.get("output_dir") or "")) / "external_contact_provenance_v2.json"
    )
    report["external_contact_provenance_sha256"] = _sha256(
        Path(report["external_contact_provenance_path"])
    )
    report["external_contact_gate_pass"] = external_pass
    report["external_collider_max_force_n"] = float(
        provenance.get("authoritative_external_collider_max_force_n", 0.0) or 0.0
    )
    report["contact_force_hard_fail_n"] = HARD_CONTACT_THRESHOLD_N
    report["contact_threshold_changed"] = False
    report["gate_checks"] = gate_checks

    matrix_checks = dict(gate_checks)
    for key in (
        "root_movement_mean_ge_gate",
        "root_movement_max_ge_gate",
        "trajectory_diversity_ge_gate",
        "all_targets_confirmed",
        "all_4_targets_confirmed",
    ):
        matrix_checks.pop(key, None)
    report["matrix_execution_checks"] = matrix_checks
    matrix_ok = all(bool(value) for value in matrix_checks.values())
    report["matrix_row_execution_ok"] = bool(matrix_ok)
    if bool(report.get("matrix_row_mode")):
        report["live_bridge_ok"] = bool(matrix_ok)
        report["gate_status"] = "matrix_row_complete" if matrix_ok else "fail"
    else:
        live_checks = dict(gate_checks)
        live_checks.pop("all_targets_confirmed", None)
        live_checks.pop("all_4_targets_confirmed", None)
        live_ok = all(bool(value) for value in live_checks.values())
        report["live_bridge_ok"] = bool(live_ok)
        report["gate_status"] = (
            "pass"
            if live_ok and bool(report.get("all_targets_confirmed"))
            else "diagnostic_pass_partial_search"
            if live_ok
            else "fail"
        )

    original_quality = {
        "quality": report.get("quality"),
        "quality_safety_rejected": report.get("quality_safety_rejected"),
        "quality_input_metrics": report.get("quality_input_metrics"),
        "quality_components": report.get("quality_components"),
    }
    metrics = dict(report.get("quality_input_metrics") or {})
    if metrics:
        metrics["safety_failure"] = bool(
            not external_pass
            or int(report.get("trajectory_segment_collision_count", 0) or 0) > 0
            or int(report.get("visual_post_guard_violation_count", 0) or 0) > 0
            or int(report.get("out_of_bounds_count", 0) or 0) > 0
        )
        contract = module.load_t32_machine_contract()
        corrected = module.compute_t32_qd_quality(metrics, allow_partial=True, contract=contract)
        report["aggregate_contact_quality_telemetry"] = original_quality
        report["quality"] = float(corrected.quality)
        report["quality_safety_rejected"] = bool(corrected.safety_rejected)
        report["quality_input_metrics"] = metrics
        report["quality_components"] = dict(corrected.components)
        report["diagnostic_qd_score"] = float(corrected.quality)
        report["qd_score"] = float(corrected.quality) if corrected.formal_ready else None


def main() -> int:
    module = _load_visual_module()
    args = module.build_argparser().parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir = output_dir.resolve()
    provenance_path = output_dir / "external_contact_provenance_v2.json"

    if not PREREGISTRATION.is_file():
        raise RuntimeError(f"missing C2b-v2 preregistration: {PREREGISTRATION}")
    if not math.isclose(float(args.contact_force_hard_fail_n), HARD_CONTACT_THRESHOLD_N, abs_tol=1.0e-12):
        raise RuntimeError("C2b-v2 requires the unchanged 0.20 N threshold")
    if bool(args.disable_trajectory_guard) or bool(args.disable_visual_integrity_guard):
        raise RuntimeError("C2b-v2 forbids disabling trajectory or visual-integrity guards")
    if float(args.visual_agent_clearance_m) + 1.0e-12 < MIN_VISUAL_SEPARATION_M:
        raise RuntimeError("C2b-v2 requires at least 0.75 m visual inter-agent separation")

    prereg = _read_json(PREREGISTRATION)
    metadata = {
        "schema": "md_qd_swarm_t32_c2b_v2_external_contact_binding_v1",
        "study_id": str(prereg.get("study_id")),
        "preregistration": str(PREREGISTRATION),
        "preregistration_sha256": _sha256(PREREGISTRATION),
        "seed": int(args.smoke_seed),
        "hard_contact_threshold_n": HARD_CONTACT_THRESHOLD_N,
        "visual_min_separation_m": MIN_VISUAL_SEPARATION_M,
        "training_or_oracle_permission": False,
    }

    original_factory = module.create_city_rescue_sensor_suite
    suites: list[_ExternalContactInstrumentedSuite] = []

    def instrumented_factory(factory_args: Any) -> _ExternalContactInstrumentedSuite:
        suite = _ExternalContactInstrumentedSuite(
            original_factory(factory_args),
            args=factory_args,
            output_path=provenance_path,
            metadata=metadata,
        )
        suites.append(suite)
        return suite

    module.create_city_rescue_sensor_suite = instrumented_factory
    original_close = module.cf2x.simulation_app.close
    deferred_close_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def deferred_close(*close_args: Any, **close_kwargs: Any) -> None:
        deferred_close_calls.append((tuple(close_args), dict(close_kwargs)))

    module.cf2x.simulation_app.close = deferred_close
    report: dict[str, Any] | None = None
    error: BaseException | None = None
    try:
        report = module.run_live_smoke(args)
        if not suites:
            raise RuntimeError("instrumented sensor factory was not reached")
        provenance = suites[-1].finalize_external(core_gate_path=output_dir / "gate_decision.json")
        report["output_dir"] = str(output_dir)
        _recompute_report_with_external_gate(module, report, provenance)
        _write_json(output_dir / "gate_decision.json", report)

        from scripts.audit_t32_visual_integrity import evaluate_visual_integrity

        visual = evaluate_visual_integrity(
            output_dir,
            min_separation_m=MIN_VISUAL_SEPARATION_M,
            contact_gate_override_pass=bool(provenance.get("external_contact_gate_pass")),
            contact_gate_override_source="external_contact_provenance_v2",
        )
        _write_json(output_dir / "visual_integrity_gate.json", visual)
        report["visual_integrity_gate"] = str(output_dir / "visual_integrity_gate.json")
        report["visual_integrity_gate_sha256"] = _sha256(output_dir / "visual_integrity_gate.json")
        report["video_export_allowed"] = bool(visual.get("video_export_allowed"))
        if not bool(visual.get("video_export_allowed")):
            report["matrix_row_execution_ok"] = False
            report["live_bridge_ok"] = False
            report["gate_status"] = "fail"
        _write_json(output_dir / "gate_decision.json", report)
    except BaseException as exc:
        error = exc
        if report is None:
            report = {
                "schema": "md_qd_swarm_t32_c2b_v2_external_contact_row_failure_v1",
                "gate_status": "fail",
                "matrix_row_execution_ok": False,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
                "output_dir": str(output_dir),
                "training_or_oracle_permission": False,
            }
        _write_json(output_dir / "gate_decision.json", report)
    finally:
        module.create_city_rescue_sensor_suite = original_factory
        module.cf2x.simulation_app.close = original_close
        try:
            if deferred_close_calls:
                close_args, close_kwargs = deferred_close_calls[-1]
                original_close(*close_args, **close_kwargs)
            else:
                original_close(wait_for_replicator=False, skip_cleanup=True)
        except TypeError:
            original_close()
        if report is not None:
            report["simulation_app_close_completed_at_utc"] = _utc_now()
            _write_json(output_dir / "gate_decision.json", report)

    print(
        json.dumps(
            {
                "gate_status": None if report is None else report.get("gate_status"),
                "matrix_row_execution_ok": False if report is None else bool(report.get("matrix_row_execution_ok")),
                "external_contact_gate_pass": False if report is None else bool(report.get("external_contact_gate_pass")),
                "video_export_allowed": False if report is None else bool(report.get("video_export_allowed")),
                "error": None if error is None else repr(error),
            },
            indent=2,
            sort_keys=True,
        )
    )
    if error is not None:
        raise error
    return 0 if bool(report and report.get("matrix_row_execution_ok")) else 2


if __name__ == "__main__":
    raise SystemExit(main())
