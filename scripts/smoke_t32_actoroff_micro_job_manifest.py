"""Command-only and fail-closed smoke tests for the actor-off JobManifest path."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
BUILDER = SCRIPTS / "build_t32_actoroff_micro_job_manifest.py"
SINGLE = SCRIPTS / "run_t32_phase03_runtime_actoroff_collection.ps1"
PARALLEL = SCRIPTS / "run_t32_phase03_runtime_actoroff_collection_parallel_shards.ps1"
MACHINE = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
BEHAVIOR = PLAN / "T32_BEHAVIOR_PRESSURE_CONTRACT_2026-07-11.json"
RUNTIME_READINESS = PLAN / "RUNTIME_BEHAVIOR_PRESSURE_READINESS.json"
QD_PROFILE = "v4_qd_hypothesis_f1_f3_diag_f2_f6"
RL_PROFILE = "v4_rl_hypothesis_f4_f5_f9_diag_f1_f2_f3_f6"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _payload_sha256(payload: dict) -> str:
    unhashed = dict(payload)
    unhashed.pop("payload_sha256", None)
    return hashlib.sha256(
        json.dumps(unhashed, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _run(args: list[str], *, expect: int = 0) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True, check=False)
    if result.returncode != expect:
        raise AssertionError(
            f"Expected exit {expect}, got {result.returncode}: {args}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return result


def _build_args(
    temp: Path,
    *,
    eligibility: Path,
    target_root: Path,
    descriptor: Path,
    gate: Path,
    output: Path,
    result_root: Path,
    seeds: list[int],
    combination_id: str = "qd_hypothesis",
    parallel_shards: int = 2,
    missing_actor_policy: str = "fail_closed",
) -> list[str]:
    return [
        sys.executable,
        str(BUILDER),
        "build",
        "--study-id",
        "actoroff_manifest_smoke",
        "--combination-id",
        combination_id,
        "--eligibility-artifact",
        str(eligibility),
        "--target-manifest-root",
        str(target_root),
        "--seeds",
        *[str(seed) for seed in seeds],
        "--descriptor-cell-ranker-checkpoint",
        str(descriptor),
        "--e8g-gate",
        str(gate),
        "--output-dir",
        str(result_root),
        "--policy-updates",
        "440",
        "--steps-per-update",
        "80",
        "--runtime-period-updates",
        "24",
        "--runtime-min-age-updates",
        "0",
        "--runtime-age-source",
        "route_chain",
        "--runtime-agent-cooldown-decisions",
        "2",
        "--runtime-max-decisions",
        "8",
        "--row-timeout-sec",
        "3600",
        "--target-count",
        "32",
        "--parallel-shards",
        str(parallel_shards),
        "--live-descriptor-mode",
        "adaptive_pool",
        "--live-descriptor-pool-size",
        "128",
        "--live-descriptor-pool-seed",
        "20260708",
        "--live-descriptor-token-index",
        "-1",
        "--candidate-top-k-per-source",
        "8",
        "--candidate-max-candidates",
        "128",
        "--candidate-ranker-top-k-per-agent",
        "16",
        "--decision-contexts",
        "route_start",
        "runtime_retask",
        "post_confirm",
        "--route-start-selector",
        "actor_off",
        "--runtime-retask-selector",
        "actor_off",
        "--post-confirm-selector",
        "actor_off",
        "--post-confirm-missing-actor-policy",
        missing_actor_policy,
        "--output",
        str(output),
    ]


def main() -> int:
    module_spec = importlib.util.spec_from_file_location("_actoroff_manifest_builder_smoke", BUILDER)
    if module_spec is None or module_spec.loader is None:
        raise AssertionError("Cannot import actor-off JobManifest builder")
    builder_module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(builder_module)
    with tempfile.TemporaryDirectory(prefix="t32_actoroff_manifest_smoke_") as raw_temp:
        temp = Path(raw_temp)
        seeds = [2026079000, 2026079001]
        machine_sha = _sha256(MACHINE)

        base_policy = temp / "base_policy.pt"
        descriptor = temp / "descriptor.pt"
        base_policy.write_bytes(b"base-policy-smoke")
        descriptor.write_bytes(b"descriptor-smoke")
        gate = temp / "e8g_gate.json"
        _write_json(gate, {"gate_status": "pass", "trained_checkpoint": str(base_policy)})

        target_root = temp / "train256_target_manifest"
        _write_json(
            target_root / "manifest_index.json",
            {
                "schema": "md_qd_swarm_s4_s5_e10_city_target_density_manifolds_v1",
                "policy_may_load_this_index": False,
                "seeds": seeds,
                "target_counts": [32],
                "constraints": {"selected_composite_profile": QD_PROFILE},
            },
        )
        eligibility = temp / "eligibility.json"
        _write_json(
            eligibility,
            {
                "schema": "md_qd_swarm_t32_plan02_profile_static_control_v3",
                "gate_status": "pass_static_profile_eligibility",
                "evidence_scope": "profile_holdout_eligibility",
                "scientific_best_profile_selected": False,
                "interpretation_contract_sha256": machine_sha,
                "profile_reports": [
                    {
                        "combination_id": "qd_hypothesis",
                        "profile": QD_PROFILE,
                        "alias": "qd_hypothesis",
                        "profile_role": "candidate",
                        "static_sanity_gate_pass": True,
                        "actoroff_micro_probe_allowed": True,
                        "eligible_for_train_side_actoroff_micro": True,
                        "eligibility_failure_reasons": [],
                    }
                ],
            },
        )

        manifest = temp / "actoroff_job.json"
        result_root = temp / "must_not_exist_command_only"
        build_args = _build_args(
            temp,
            eligibility=eligibility,
            target_root=target_root,
            descriptor=descriptor,
            gate=gate,
            output=manifest,
            result_root=result_root,
            seeds=seeds,
        )
        _run(build_args)
        _run([sys.executable, str(BUILDER), "validate", "--job-manifest", str(manifest), "--quiet"])

        # Positive: H-RL is allowed to collect only a bounded micro probe when
        # the authoritative runtime-readiness artifact is current and all of
        # its registered runtime axes are source-ready.
        behavior_sha = _sha256(BEHAVIOR)
        readiness_payload = json.loads(RUNTIME_READINESS.read_text(encoding="utf-8-sig"))
        readiness_errors = builder_module._runtime_readiness_errors(
            readiness_payload,
            machine_sha256=machine_sha,
            behavior_sha256=behavior_sha,
            runtime_axes=["f4", "f5", "f9"],
        )
        if readiness_errors:
            raise AssertionError(f"Current runtime readiness is invalid: {readiness_errors}")

        rl_target_root = temp / "train256_rl_target_manifest"
        _write_json(
            rl_target_root / "manifest_index.json",
            {
                "schema": "md_qd_swarm_s4_s5_e10_city_target_density_manifolds_v1",
                "policy_may_load_this_index": False,
                "seeds": seeds,
                "target_counts": [32],
                "constraints": {"selected_composite_profile": RL_PROFILE},
            },
        )
        rl_eligibility = temp / "rl_eligibility.json"
        _write_json(
            rl_eligibility,
            {
                "schema": "md_qd_swarm_t32_plan02_profile_static_control_v3",
                "gate_status": "pass_static_profile_eligibility",
                "evidence_scope": "profile_holdout_eligibility",
                "scientific_best_profile_selected": False,
                "interpretation_contract_sha256": machine_sha,
                "profile_reports": [
                    {
                        "combination_id": "rl_hypothesis",
                        "profile": RL_PROFILE,
                        "alias": "rl_hypothesis",
                        "profile_role": "candidate",
                        "static_sanity_gate_pass": True,
                        "actoroff_micro_probe_allowed": True,
                        "eligible_for_train_side_actoroff_micro": True,
                        "eligibility_failure_reasons": [],
                    }
                ],
            },
        )
        rl_manifest = temp / "actoroff_rl_job.json"
        _run(
            _build_args(
                temp,
                eligibility=rl_eligibility,
                target_root=rl_target_root,
                descriptor=descriptor,
                gate=gate,
                output=rl_manifest,
                result_root=temp / "rl_probe_result",
                seeds=seeds,
                combination_id="rl_hypothesis",
            )
        )
        _run([sys.executable, str(BUILDER), "validate", "--job-manifest", str(rl_manifest), "--quiet"])
        rl_payload = json.loads(rl_manifest.read_text(encoding="utf-8"))
        runtime_binding = (rl_payload.get("contracts") or {}).get("runtime_behavior_pressure")
        if not isinstance(runtime_binding, dict) or runtime_binding.get("required_runtime_axes") != [
            "f4",
            "f5",
            "f9",
        ]:
            raise AssertionError("H-RL job did not bind exact runtime readiness axes")

        # Negative readiness cases exercise the root gate without mutating the
        # authoritative readiness artifact.
        for mutation_name, mutate in (
            ("failed", lambda payload: payload.update({"passed": False, "error_count": 1})),
            ("stale_machine", lambda payload: payload.update({"machine_contract_sha256": "0" * 64})),
            (
                "axis_not_ready",
                lambda payload: payload["source_readiness"]["f9"].update({"source_ready": False}),
            ),
        ):
            mutated = json.loads(json.dumps(readiness_payload))
            mutate(mutated)
            if not builder_module._runtime_readiness_errors(
                mutated,
                machine_sha256=machine_sha,
                behavior_sha256=behavior_sha,
                runtime_axes=["f4", "f5", "f9"],
            ):
                raise AssertionError(f"Runtime readiness negative case was accepted: {mutation_name}")

        missing_runtime_binding = temp / "missing_runtime_binding.json"
        missing_runtime_payload = json.loads(rl_manifest.read_text(encoding="utf-8"))
        missing_runtime_payload["contracts"]["runtime_behavior_pressure"] = None
        missing_runtime_payload["payload_sha256"] = _payload_sha256(missing_runtime_payload)
        _write_json(missing_runtime_binding, missing_runtime_payload)
        _run(
            [
                sys.executable,
                str(BUILDER),
                "validate",
                "--job-manifest",
                str(missing_runtime_binding),
                "--quiet",
            ],
            expect=2,
        )

        single = _run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(SINGLE),
                "-JobManifest",
                str(manifest),
                "-CommandOnly",
            ]
        )
        single_plan = json.loads(single.stdout)
        single_args = list(single_plan["arguments"])
        required_tokens = {
            "--enable-t32-candidate-action-actor-post-confirm",
            "--t32-candidate-action-post-confirm-selector",
            "--t32-candidate-action-post-confirm-missing-actor-policy",
            "fail_closed",
        }
        if not required_tokens.issubset(set(single_args)):
            raise AssertionError(f"Single command misses post-confirm contract tokens: {single_args}")

        parallel = _run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(PARALLEL),
                "-JobManifest",
                str(manifest),
                "-CommandOnly",
            ]
        )
        parallel_plan = json.loads(parallel.stdout)
        if int(parallel_plan["parallel_shards"]) != 2 or int(parallel_plan["row_count"]) != 2:
            raise AssertionError(f"Unexpected parallel command plan: {parallel_plan}")
        if result_root.exists():
            raise AssertionError("CommandOnly created the configured collection output directory")

        # Negative: protected split path.
        protected = _build_args(
            temp,
            eligibility=eligibility,
            target_root=target_root,
            descriptor=descriptor,
            gate=gate,
            output=temp / "protected.json",
            result_root=temp / "validation64_forbidden",
            seeds=seeds,
        )
        _run(protected, expect=2)

        # Negative: frozen control and legacy/default paths do not gain probe permission.
        frozen_control = _build_args(
            temp,
            eligibility=eligibility,
            target_root=target_root,
            descriptor=descriptor,
            gate=gate,
            output=temp / "frozen_control.json",
            result_root=temp / "frozen_control_result",
            seeds=seeds,
            combination_id="frozen_v2b_control",
        )
        _run(frozen_control, expect=2)

        # Negative: row and parallel caps.
        too_many = _build_args(
            temp,
            eligibility=eligibility,
            target_root=target_root,
            descriptor=descriptor,
            gate=gate,
            output=temp / "too_many.json",
            result_root=temp / "too_many_result",
            seeds=list(range(2026079000, 2026079009)),
            parallel_shards=5,
        )
        _run(too_many, expect=2)

        # Negative: blocked eligibility.
        blocked = temp / "blocked_eligibility.json"
        blocked_payload = json.loads(eligibility.read_text(encoding="utf-8"))
        blocked_payload["gate_status"] = "fail_static_profile_eligibility_or_not_run"
        blocked_payload["profile_reports"][0]["eligible_for_train_side_actoroff_micro"] = False
        _write_json(blocked, blocked_payload)
        _run(
            _build_args(
                temp,
                eligibility=blocked,
                target_root=target_root,
                descriptor=descriptor,
                gate=gate,
                output=temp / "blocked_job.json",
                result_root=temp / "blocked_result",
                seeds=seeds,
            ),
            expect=2,
        )

        # Negative: actor-on fallback is not legal in an actor-off job.
        fallback_args = _build_args(
            temp,
            eligibility=eligibility,
            target_root=target_root,
            descriptor=descriptor,
            gate=gate,
            output=temp / "fallback.json",
            result_root=temp / "fallback_result",
            seeds=seeds,
            missing_actor_policy="heuristic_fallback",
        )
        _run(fallback_args, expect=2)

        # Negative: canonical payload tampering.
        tampered = temp / "tampered.json"
        tampered_payload = json.loads(manifest.read_text(encoding="utf-8"))
        tampered_payload["budget"]["runtime_max_decisions"] = 7
        _write_json(tampered, tampered_payload)
        _run(
            [sys.executable, str(BUILDER), "validate", "--job-manifest", str(tampered), "--quiet"],
            expect=2,
        )

        # Negative: missing required field remains blocked even with a fresh self-hash.
        missing = temp / "missing_field.json"
        missing_payload = json.loads(manifest.read_text(encoding="utf-8"))
        missing_payload.pop("descriptor")
        missing_payload["payload_sha256"] = _payload_sha256(missing_payload)
        _write_json(missing, missing_payload)
        _run(
            [sys.executable, str(BUILDER), "validate", "--job-manifest", str(missing), "--quiet"],
            expect=2,
        )

        # Negative: a legacy/default-driven schema cannot be re-hashed into validity.
        legacy = temp / "legacy_schema.json"
        legacy_payload = json.loads(manifest.read_text(encoding="utf-8"))
        legacy_payload["schema"] = "md_qd_swarm_t32_actoroff_micro_job_v0_default_driven"
        legacy_payload["payload_sha256"] = _payload_sha256(legacy_payload)
        _write_json(legacy, legacy_payload)
        _run(
            [sys.executable, str(BUILDER), "validate", "--job-manifest", str(legacy), "--quiet"],
            expect=2,
        )

    print(
        json.dumps(
            {
                "status": "pass",
                "positive_smokes": [
                    "qd_build_validate",
                    "rl_runtime_readiness_bound_build_validate",
                    "single_command_only",
                    "parallel_command_only",
                ],
                "negative_smokes": [
                    "runtime_readiness_failed_stale_or_axis_not_ready",
                    "runtime_readiness_binding_missing",
                    "protected_split",
                    "frozen_control_probe_blocked",
                    "row_parallel_caps",
                    "blocked_eligibility",
                    "heuristic_fallback",
                    "payload_tamper",
                    "missing_required_field",
                    "legacy_schema",
                ],
                "collection_started": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
