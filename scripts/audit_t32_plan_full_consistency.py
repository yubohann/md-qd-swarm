"""Audit the active T32 plans against their machine-readable authority.

This audit checks structure and scoped semantics.  It intentionally does not
treat a keyword found anywhere in the plan directory as evidence that a
contract is satisfied, and it does not judge algorithm performance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import update_t32_current_status as current_status  # noqa: E402

PLAN_DIR = ROOT / "T32_SPLIT_PLANS_2026-07-07"
STATUS_NAME = "CURRENT_STATUS.json"
MACHINE_CONTRACT_NAME = "T32_MACHINE_CONTRACT_2026-07-11.json"
BEHAVIOR_CONTRACT_NAME = "T32_BEHAVIOR_PRESSURE_CONTRACT_2026-07-11.json"
HISTORICAL_CALIBRATION_SUMMARY = (
    ROOT
    / "paper_notes"
    / "t32_plan02_v3_profile_static_sanity_v3_profile_static_sanity_20260711b"
    / "profile_static_sanity_summary.json"
)

# Kept as a literal compatibility marker for audit_t32_phase03_known_gaps.py.
COMPATIBILITY_SCHEMA = "md_qd_swarm_t32_full_plan_consistency_audit_v1"
SCHEMA = "md_qd_swarm_t32_full_plan_consistency_audit_v2"

ACTIVE_PLAN_RE = re.compile(r"^(?P<index>0[0-9]|1[0-6])_[^/]+\.md$")

BAD_PATTERNS: dict[str, tuple[str, ...]] = {
    "unconditional_all_baseline_rerun": (
        r"所有\s*baseline\s*必须.*重跑",
        r"all baselines (?:must )?(?:be )?rerun",
        r"all baseline rows (?:must )?(?:be )?rerun",
        r"全部方法.*同合约.*重跑",
        r"所有方法.*重跑",
        r"重跑所有",
        r"full rerun of all",
    ),
    "obsolete_version_wording": (
        r"Plan02 v1e",
        r"Phase06/v2",
        r"v2 benchmark",
    ),
    "old_feature_dim_formal_risk": (
        r"candidate_feature_dim\s*=\s*(68|85|93|103)",
    ),
    "c3_actor_critic_conflict": (
        r"^\s*C3\s+[^:\n]*actor-critic\s*:",
        r"^\s*C3\s+[^:\n]*actor critic\s*:",
        r"C3\s+U120/U220\s+short-budget actor-critic",
        r"C3\s*=\s*(?:true\s*)?actor-critic",
    ),
    "external_baseline_overclaim": (
        r"MARVEL\s*/\s*DARE-style candidate source\s+机械入口：已实现",
        r"^\s*实现\s*MARVEL/DARE\s*$",
        r"^\s*击败\s*MARVEL/DARE\s*$",
        r"MARVEL-style.*机械.*已实现",
        r"DARE-style.*机械.*已实现",
    ),
    "teacher_or_posthoc_proves_success": (
        r"RL-on is proven by teacher_score warm start",
        r"QD is proven by archive_cell_count",
        r"teacher_score\s*(?:可以|能|已经)?\s*证明\s*(?:true\s*)?RL",
        r"archive_cell_count\s*(?:可以|能|已经)?\s*证明\s*(?:online\s*)?QD",
    ),
}

NEGATION_RE = re.compile(
    r"(?:不得|严禁|禁止|不能|不可|不允许|不要|不再|并非|不是|不等于|错误|失效|"
    r"do\s+not|does\s+not|must\s+not|should\s+not|cannot|can't|never|"
    r"forbidden|incorrect|invalid|rather\s+than)",
    flags=re.IGNORECASE,
)

VALIDATION_TUNING_PATTERNS = (
    r"validation64.{0,100}(?:用于|用来|拿来|根据|基于|负责).{0,100}"
    r"(?:调(?:整|参|权重)?|选择|挑选|挑|搜索|sweep|early stopping)",
    r"(?:根据|基于|使用|用).{0,40}validation64.{0,100}"
    r"(?:调(?:整|参|权重)?|选择|挑选|挑|搜索|sweep|early stopping)",
    r"(?:use|using|from|on)\s+validation64.{0,100}"
    r"(?:tune|adjust|select|choose|sweep|optimi[sz]e|early[- ]stop)",
    r"(?:tune|adjust|select|choose|sweep|optimi[sz]e).{0,100}"
    r"(?:reward|checkpoint|profile|candidate|descriptor).{0,60}validation64",
)

FULL_EPISODE_EQUALITY_PATTERNS = (
    r"(?:整局|全局|整个 episode).{0,60}(?:candidate(?:_set)? hash|candidate_set_hash)"
    r".{0,40}(?:必须|要求|始终|永远).{0,30}(?:相同|一致)",
    r"(?:full|entire)[- ]episode.{0,60}candidate(?:[-_ ]set)?[-_ ]hash"
    r".{0,40}(?:must|required).{0,30}(?:equal|identical|same)",
)

EXPECTED_PITFALL_IDS = {f"P{index:02d}" for index in range(1, 32)}
REQUIRED_GATE_IDS = {
    "G_STATIC_PROFILE_ELIGIBILITY",
    "G_C2_ORACLE_MICRO",
    "G_C2_ORACLE_RETRAIN",
    "G_DESCRIPTOR_CAUSALITY_SMOKE",
    "G_DESCRIPTOR_CAUSALITY_FORMAL",
    "G_RL_PRIMARY_ACTOROFF",
    "G_STRONG_BASELINE",
    "G_BLIND_REPORT",
}


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="strict")


def _reject_non_finite(value: str) -> None:
    raise ValueError(f"non-finite JSON number is forbidden: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in pairs:
        if key in payload:
            raise ValueError(f"duplicate JSON key is forbidden: {key!r}")
        payload[key] = value
    return payload


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(
        _read(path),
        parse_constant=_reject_non_finite,
        object_pairs_hook=_reject_duplicate_keys,
    )
    if not isinstance(value, dict):
        raise ValueError(f"top-level JSON value must be an object, got {type(value).__name__}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{64}", str(value or ""), flags=re.IGNORECASE))


def _resolve(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def _line_hits(path: Path, text: str, pattern: str) -> list[dict[str, Any]]:
    regex = re.compile(pattern, flags=re.IGNORECASE)
    hits: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if regex.search(line):
            hits.append(
                {
                    "file": path.name,
                    "line": line_no,
                    "text": line.strip(),
                    "pattern": pattern,
                }
            )
    return hits


def _matching_lines(
    path: Path,
    text: str,
    patterns: Iterable[str],
    *,
    exclude_negated: bool = False,
) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for pattern in patterns:
        for hit in _line_hits(path, text, pattern):
            if exclude_negated and NEGATION_RE.search(str(hit["text"])):
                continue
            key = (int(hit["line"]), str(hit["pattern"]))
            if key not in seen:
                hits.append(hit)
                seen.add(key)
    return hits


def _is_nonprescriptive_context(text: str, line_no: int) -> bool:
    """Return true for a prohibition or an explicitly historical/risk example."""
    lines = text.splitlines()
    index = max(0, line_no - 1)
    line = lines[index] if index < len(lines) else ""
    if NEGATION_RE.search(line):
        return True
    if re.search(r"(?:污染|过度解释|历史(?:坑|错误|用法)?|旧(?:结论|用法)|反例|误用|风险)", line):
        return True
    context = "\n".join(lines[max(0, index - 6) : index + 1])
    return bool(
        re.search(
            r"(?:^|\n)\s*(?:#{1,6}\s*)?(?:\d+(?:\.\d+)*[.、]?\s*)?"
            r"(?:(?:当前)|(?:current\s+))?(?:禁止|严禁|不得|不可|forbidden)\b|"
            r"(?:gate|阶段).{0,30}(?:未通过|失败).{0,20}(?:禁止|不得)",
            context,
            flags=re.IGNORECASE,
        )
    )


def _section(text: str, heading_pattern: str) -> tuple[int | None, str]:
    lines = text.splitlines()
    heading_re = re.compile(heading_pattern, flags=re.IGNORECASE)
    start: int | None = None
    level = 0
    for index, line in enumerate(lines):
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if heading and heading_re.search(heading.group(2)):
            start = index
            level = len(heading.group(1))
            break
    if start is None:
        return None, ""
    end = len(lines)
    for index in range(start + 1, len(lines)):
        heading = re.match(r"^(#{1,6})\s+", lines[index])
        if heading and len(heading.group(1)) <= level:
            end = index
            break
    return start + 1, "\n".join(lines[start:end])


def _nested_keys(value: Any, prefix: str = "") -> list[str]:
    keys: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_path = f"{prefix}.{key}" if prefix else str(key)
            keys.append(child_path)
            keys.extend(_nested_keys(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            keys.extend(_nested_keys(child, f"{prefix}[{index}]"))
    return keys


def _active_plan_files(plan_dir: Path) -> tuple[dict[int, Path], list[str]]:
    indexed: dict[int, Path] = {}
    errors: list[str] = []
    for path in sorted(plan_dir.glob("*.md")):
        if not path.is_file() or ".pre_authority_rewrite_" in path.name:
            continue
        match = ACTIVE_PLAN_RE.fullmatch(path.name)
        if not match:
            continue
        index = int(match.group("index"))
        if index in indexed:
            errors.append(
                f"duplicate active Plan{index:02d}: {indexed[index].name!r} and {path.name!r}"
            )
        else:
            indexed[index] = path
    missing = sorted(set(range(17)) - set(indexed))
    if missing:
        errors.append(f"missing active plan indices: {missing}")
    return indexed, errors


class AuditBuilder:
    def __init__(self) -> None:
        self.checks: dict[str, dict[str, Any]] = {}
        self.errors: list[str] = []

    def add(
        self,
        check_id: str,
        passed: bool,
        summary: str,
        *,
        expected: Any = None,
        observed: Any = None,
        hits: list[dict[str, Any]] | None = None,
    ) -> None:
        record: dict[str, Any] = {"passed": bool(passed), "summary": summary}
        if expected is not None:
            record["expected"] = expected
        if observed is not None:
            record["observed"] = observed
        if hits is not None:
            record["hits"] = hits
        self.checks[check_id] = record
        if not passed:
            self.errors.append(f"{check_id}: {summary}")


def _load_required_json(
    builder: AuditBuilder,
    check_id: str,
    path: Path,
) -> dict[str, Any] | None:
    try:
        value = _load_json(path)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        builder.add(
            check_id,
            False,
            f"cannot read a valid UTF-8 JSON object: {exc}",
            observed={"path": str(path)},
        )
        return None
    builder.add(check_id, True, "valid UTF-8 JSON object", observed={"path": str(path)})
    return value


def _audit_qd_archive_score_semantics(
    builder: AuditBuilder,
    project_root: Path,
) -> None:
    try:
        root_text = str(project_root)
        if root_text not in sys.path:
            sys.path.insert(0, root_text)
        from scripts.audit_t32_qd_archive_semantics import run_audit

        report = run_audit()
        passed = bool(report.get("passed")) and int(report.get("error_count", -1)) == 0
        evidence: Any = {
            "schema": report.get("schema"),
            "error_count": report.get("error_count"),
            "failed_checks": [
                item.get("id")
                for item in report.get("checks") or []
                if not bool((item or {}).get("passed"))
            ],
        }
    except Exception as exc:
        passed = False
        evidence = repr(exc)
    builder.add(
        "qd_archive_formal_score_fail_closed",
        passed,
        (
            "new archive artifacts expose search score only as diagnostic and "
            "formal reads require a ready corrected_qd_score"
            if passed
            else "QD archive score admission semantics audit failed"
        ),
        observed=evidence,
    )


def _audit_status_sources(
    builder: AuditBuilder,
    project_root: Path,
    status: dict[str, Any] | None,
) -> None:
    if status is None:
        builder.add(
            "status_source_integrity",
            False,
            "CURRENT_STATUS could not be parsed, so source records cannot be verified",
        )
        return
    sources = status.get("sources")
    if not isinstance(sources, dict) or not sources:
        builder.add(
            "status_source_integrity",
            False,
            "CURRENT_STATUS.sources must be a non-empty object",
            observed=sources,
        )
        return
    hits: list[dict[str, Any]] = []
    problems: list[str] = []
    for name, record in sorted(sources.items()):
        if not isinstance(record, dict) or not str(record.get("path", "")).strip():
            problems.append(f"{name}: missing source object/path")
            continue
        path = _resolve(project_root, str(record["path"]))
        exists = path.is_file()
        observed = {
            "source": name,
            "path": str(path),
            "exists": exists,
            "declared_exists": record.get("exists"),
        }
        if exists:
            observed["sha256"] = _sha256(path)
            observed["size_bytes"] = path.stat().st_size
        hits.append(observed)
        if record.get("exists") is not exists:
            problems.append(f"{name}: declared exists={record.get('exists')!r}, actual={exists!r}")
        if not exists:
            if bool(record.get("optional_pending")) and str(record.get("pending_reason", "")).strip():
                observed["optional_pending"] = True
                continue
            problems.append(f"{name}: source file is missing: {path}")
            continue
        expected_sha = str(record.get("sha256", "")).lower()
        if expected_sha != str(observed["sha256"]).lower():
            problems.append(
                f"{name}: sha256 drift expected={expected_sha!r} actual={observed['sha256']!r}"
            )
        if record.get("size_bytes") != observed["size_bytes"]:
            problems.append(
                f"{name}: size drift expected={record.get('size_bytes')!r} "
                f"actual={observed['size_bytes']!r}"
            )
    builder.add(
        "status_source_integrity",
        not problems,
        "all CURRENT_STATUS source paths, hashes and sizes match"
        if not problems
        else "; ".join(problems),
        hits=hits,
    )


def _audit_c2b_execution_progress_status(
    builder: AuditBuilder,
    status: dict[str, Any] | None,
    contract_path: Path,
) -> None:
    """Ensure CURRENT_STATUS cannot silently call a live C2b study ``not_run``.

    This is deliberately a provenance audit only.  It reconstructs the
    source-bound execution-progress snapshot through the status updater's
    fail-closed helper and compares it with the rendered authority.  It never
    reads candidate outcomes or evaluates a C2b headroom gate.

    The progress helper intentionally never reads a gate, so a fully written
    study remains ``execution_complete_audit_pending`` in that narrow
    provenance view even after the dedicated gate auditor has produced a
    terminal scientific status.  Requiring literal equality in that case
    creates a false inconsistency: a correctly rendered
    ``micro_failed_no_retrain`` would be rejected merely because the immutable
    action-row scanner does not inspect the gate.  A terminal status is
    therefore accepted only after all action rows are present *and* the
    rendered authority carries an explicit gate status.
    """

    if status is None or not contract_path.is_file():
        builder.add(
            "c2b_execution_progress_status_binding",
            False,
            "CURRENT_STATUS or machine contract is unavailable for C2b execution-progress binding",
        )
        return
    try:
        discovered, diagnostics = current_status._discover_current_c2b_execution_progress(
            _sha256(contract_path)
        )
    except Exception as exc:  # Defensive: a status audit must report, not crash.
        builder.add(
            "c2b_execution_progress_status_binding",
            False,
            f"C2b execution-progress discovery failed: {exc}",
        )
        return
    authority = status.get("c2_oracle_authority") or {}
    failures: list[str] = []
    observed: dict[str, Any] = {"diagnostics": diagnostics, "modes": {}}
    for mode, authority_key in (("micro", "c2b_slate_micro"), ("confirmatory", "c2b_slate_confirmatory")):
        status_row = dict(authority.get(authority_key) or {})
        rendered = status_row.get("execution_progress")
        expected = discovered.get(mode)
        rendered_status = str(status_row.get("status") or "")
        rendered_gate_status = str(status_row.get("gate_status") or "")
        terminal_statuses = (
            {
                "micro_failed_no_retrain",
                "micro_failed_futility_no_retrain",
                "micro_pass_confirmatory_preregistration_required",
                "pass_scale_to_registered_confirmatory_only",
            }
            if mode == "micro"
            else {
                "confirmatory_failed_no_retrain",
                "confirmatory_gate_pass_preregistration_invalid",
                "pass_c3_data_manifest_required",
            }
        )
        expected_state = str(expected.get("execution_state")) if expected else "not_run"
        terminal_status_is_consistent = (
            expected is not None
            and (
                expected_state == "execution_complete_audit_pending"
                or (
                    mode == "micro"
                    and expected_state == "execution_started_gate_pending"
                    and rendered_status == "micro_failed_futility_no_retrain"
                    and status_row.get("early_stop") is True
                    and status_row.get("scientific_failure_not_execution_failure") is True
                    and rendered_gate_status
                    == "fail_c2b_micro_futility_mathematically_unreachable"
                )
            )
            and rendered_status in terminal_statuses
            and bool(rendered_gate_status)
        )
        observed["modes"][mode] = {
            "rendered_execution_state": (
                rendered.get("execution_state") if isinstance(rendered, dict) else None
            ),
            "discovered_execution_state": expected.get("execution_state") if expected else None,
            "rendered_status": rendered_status or None,
            "rendered_gate_status": rendered_gate_status or None,
            "terminal_status_is_consistent": terminal_status_is_consistent,
            "rendered_rows": (
                [rendered.get("observed_action_rows"), rendered.get("expected_action_rows")]
                if isinstance(rendered, dict)
                else None
            ),
            "discovered_rows": (
                [expected.get("observed_action_rows"), expected.get("expected_action_rows")]
                if expected
                else None
            ),
        }
        if (dict(rendered) if isinstance(rendered, dict) else None) != expected:
            failures.append(f"{mode}: CURRENT_STATUS execution-progress snapshot is stale or mismatched")
        if (
            rendered_status != expected_state
            and not terminal_status_is_consistent
            and expected is not None
        ):
            failures.append(
                f"{mode}: CURRENT_STATUS status={rendered_status!r} does not reflect execution state {expected_state!r}"
            )
        if mode == "micro" and rendered_status in {
            "micro_failed_no_retrain",
            "micro_failed_futility_no_retrain",
        }:
            forced_stage = dict((status.get("stage_status") or {}).get("forced_candidate_oracle") or {})
            expected_forced_status = (
                "c2b_micro_failed_futility_no_retrain"
                if rendered_status == "micro_failed_futility_no_retrain"
                else "c2b_micro_failed_no_retrain"
            )
            if str(forced_stage.get("status") or "") != expected_forced_status:
                failures.append(
                    "micro: terminal failed C2b gate must override noncontrolling execution-progress "
                    "scan in stage_status.forced_candidate_oracle"
                )
    builder.add(
        "c2b_execution_progress_status_binding",
        not failures,
        "CURRENT_STATUS C2b execution-progress snapshots match source-bound JobManifest/parallel-plan/result artifacts"
        if not failures
        else "; ".join(failures),
        observed=observed,
    )


def _audit_fresh_static_binding_status(
    builder: AuditBuilder,
    status: dict[str, Any] | None,
) -> None:
    """Check that descriptor static status is derived from its immutable inputs."""

    if status is None:
        builder.add(
            "fresh_static_binding_status_binding",
            False,
            "CURRENT_STATUS is unavailable for fresh static-binding status binding",
        )
        return
    try:
        gate_path, gate, diagnostics = current_status._discover_current_fresh_static_binding_gate()
    except Exception as exc:  # Defensive: report source-discovery failures instead of crashing the audit.
        builder.add(
            "fresh_static_binding_status_binding",
            False,
            f"fresh static-binding discovery failed: {exc}",
        )
        return

    authority = status.get("descriptor_causality_authority") or {}
    rendered = dict(authority.get("fresh_static_binding") or {})
    source = dict((status.get("sources") or {}).get("fresh_static_binding_gate_v2") or {})
    stage = dict((status.get("stage_status") or {}).get("descriptor_static_binding") or {})
    smoke_stage = dict((status.get("stage_status") or {}).get("descriptor_causality_smoke") or {})
    failures: list[str] = []
    observed: dict[str, Any] = {
        "discovery_diagnostics": diagnostics,
        "discovered_gate_path": current_status._rel(gate_path) if gate_path is not None else None,
        "rendered_status": rendered.get("status"),
        "rendered_gate_status": rendered.get("gate_status"),
        "stage_status": stage.get("status"),
        "smoke_stage_status": smoke_stage.get("status"),
    }
    expected_status = (
        "descriptor_static_binding_complete_smoke_manifest_allowed"
        if gate_path is not None
        else "descriptor_static_binding_missing_or_invalid"
    )
    if str(rendered.get("status") or "") != expected_status:
        failures.append("descriptor authority status does not match source-bound discovery")
    if str(stage.get("status") or "") != expected_status:
        failures.append("descriptor static-binding stage status does not match source-bound discovery")
    if gate_path is None:
        if source.get("exists") is not False:
            failures.append("missing/invalid descriptor gate must render as a pending source")
        if str(smoke_stage.get("status") or "") != "blocked":
            failures.append("descriptor smoke must remain blocked without a source-bound static gate")
    else:
        if str(rendered.get("gate_status") or "") != str(gate.get("gate_status") or ""):
            failures.append("descriptor authority gate status is stale")
        if str(rendered.get("unlocks") or "") != current_status.FRESH_STATIC_BINDING_UNLOCK:
            failures.append("descriptor authority unlock scope is overstated or stale")
        if rendered.get("descriptor_causality_completed") is not False:
            failures.append("fresh static binding must not be rendered as descriptor causality completion")
        if rendered.get("formal_qd_archive_claim_unlocked") is not False:
            failures.append("fresh static binding must not unlock a formal QD archive claim")
        if rendered.get("runtime_or_training_permission") is not False:
            failures.append("fresh static binding must not grant runtime or training permission")
        smoke_status = str(smoke_stage.get("status") or "")
        allowed_smoke_statuses = {
            "activation_smoke_ready",
            "activation_smoke_running",
            "activation_smoke_complete",
            "activation_smoke_failed_no_formal_followup",
            "activation_smoke_complete_failed_or_inconclusive",
        }
        if smoke_status not in allowed_smoke_statuses:
            failures.append(
                "descriptor smoke stage must be a source-bound activation-only state, not formal evidence"
            )
        activation = dict((status.get("descriptor_causality_authority") or {}).get("activation_smoke") or {})
        if activation.get("formal_descriptor_causality_established") is not False:
            failures.append("descriptor activation smoke must not establish formal causality")
        if activation.get("formal_qd_archive_claim_unlocked") is not False:
            failures.append("descriptor activation smoke must not unlock formal QD archive claims")
        if (
            source.get("exists") is not True
            or str(source.get("path") or "").replace("\\", "/") != current_status._rel(gate_path)
            or str(source.get("sha256") or "").lower() != _sha256(gate_path)
        ):
            failures.append("CURRENT_STATUS fresh static-binding source is stale or mismatched")
    builder.add(
        "fresh_static_binding_status_binding",
        not failures,
        "CURRENT_STATUS descriptor static-binding authority and activation-only smoke state are source-bound"
        if not failures
        else "; ".join(failures),
        observed=observed,
    )


def _audit_contract_binding(
    builder: AuditBuilder,
    contract_path: Path,
    status: dict[str, Any] | None,
    contract: dict[str, Any] | None,
    summary: dict[str, Any] | None,
) -> None:
    if contract is None or not contract_path.is_file():
        builder.add("machine_contract_binding", False, "machine contract is unavailable")
        return
    actual_hash = _sha256(contract_path)
    actual_version = contract.get("contract_version")
    artifact_hash = summary.get("machine_contract_sha256") if summary else None
    interpretation_hash = summary.get("interpretation_contract_sha256") if summary else None
    interpretation_version = summary.get("interpretation_contract_version") if summary else None
    declared_differs = summary.get("artifact_contract_differs_from_current") if summary else None
    computed_differs = (
        str(artifact_hash).lower() != actual_hash
        if _is_sha256(artifact_hash)
        else None
    )
    observed = {
        "actual_sha256": actual_hash,
        "actual_version": actual_version,
        "status_sha256": status.get("machine_contract_sha256") if status else None,
        "status_version": status.get("machine_contract_version") if status else None,
        "summary_artifact_contract_sha256": artifact_hash,
        "summary_interpretation_contract_sha256": interpretation_hash,
        "summary_interpretation_contract_version": interpretation_version,
        "summary_artifact_contract_differs_from_current": declared_differs,
        "computed_artifact_contract_differs_from_current": computed_differs,
    }
    failures: list[str] = []
    if status is None:
        failures.append("CURRENT_STATUS unavailable")
    else:
        if str(status.get("machine_contract_sha256", "")).lower() != actual_hash:
            failures.append("CURRENT_STATUS machine_contract_sha256 is stale")
        if status.get("machine_contract_version") != actual_version:
            failures.append("CURRENT_STATUS machine_contract_version is stale")
        source = status.get("sources", {}).get("machine_contract", {})
        if not isinstance(source, dict) or str(source.get("sha256", "")).lower() != actual_hash:
            failures.append("CURRENT_STATUS.sources.machine_contract.sha256 is stale")
        expected_contract_source = f"T32_SPLIT_PLANS_2026-07-07/{MACHINE_CONTRACT_NAME}"
        if not isinstance(source, dict) or str(source.get("path", "")).replace("\\", "/") != expected_contract_source:
            failures.append("CURRENT_STATUS.sources.machine_contract.path does not name the authority contract")
        contract_summary_path = str(
            contract.get("artifacts", {}).get("latest_profile_static_summary", "")
        ).replace("\\", "/")
        status_summary_source = status.get("sources", {}).get("latest_profile_static_summary", {})
        status_summary_path = (
            str(status_summary_source.get("path", "")).replace("\\", "/")
            if isinstance(status_summary_source, dict)
            else ""
        )
        if not contract_summary_path or status_summary_path != contract_summary_path:
            failures.append("CURRENT_STATUS and machine contract point to different latest static summaries")
        expected_status_path = "T32_SPLIT_PLANS_2026-07-07/CURRENT_STATUS.json"
        authority_status_path = str(
            contract.get("authority", {}).get("current_status_json", "")
        ).replace("\\", "/")
        if authority_status_path != expected_status_path:
            failures.append("machine contract authority.current_status_json is not the canonical status path")
    if summary is None:
        failures.append("latest static summary unavailable")
    else:
        if not _is_sha256(artifact_hash):
            failures.append("latest static summary artifact machine_contract_sha256 is not a valid SHA256")
        if str(interpretation_hash or "").lower() != actual_hash:
            failures.append("latest static summary interpretation_contract_sha256 is stale")
        if interpretation_version != actual_version:
            failures.append("latest static summary interpretation_contract_version is stale")
        if declared_differs is not computed_differs:
            failures.append(
                "latest static summary artifact_contract_differs_from_current does not match its hashes"
            )
        if summary.get("base_tag") == "v3_profile_static_sanity_20260711b" and declared_differs is not True:
            failures.append("20260711b must explicitly preserve its historical artifact-contract mismatch")
        if status is not None:
            interpretation = status.get("latest_profile_artifact_interpretation", {})
            if not isinstance(interpretation, dict):
                interpretation = {}
            expected_status_binding = {
                "artifact_contract_sha256": artifact_hash,
                "interpretation_contract_sha256": actual_hash,
                "interpretation_contract_version": actual_version,
                "artifact_contract_differs_from_current": computed_differs,
            }
            for key, expected in expected_status_binding.items():
                if interpretation.get(key) != expected:
                    failures.append(
                        f"CURRENT_STATUS latest-profile {key} expected={expected!r} "
                        f"actual={interpretation.get(key)!r}"
                    )
    builder.add(
        "machine_contract_binding",
        not failures,
        "status and latest summary preserve artifact provenance and bind current interpretation"
        if not failures
        else "; ".join(failures),
        expected={
            "current_sha256": actual_hash,
            "current_version": actual_version,
            "artifact_hash_preserved": True,
        },
        observed=observed,
    )


def _audit_calibration_summary(
    builder: AuditBuilder,
    status: dict[str, Any] | None,
    contract: dict[str, Any] | None,
    summary: dict[str, Any] | None,
) -> None:
    if summary is None:
        builder.add("calibration_20260711b_boundary", False, "latest static summary is unavailable")
        return
    root_forbidden_best_keys = [
        key
        for key in summary
        if key.lower() in {"best_profile", "best_profile_alias", "selected_best_profile"}
    ]
    nested_forbidden_best_keys = [
        key
        for key in _nested_keys(summary)
        if key.rsplit(".", 1)[-1].lower()
        in {"best_profile", "best_profile_alias", "selected_best_profile"}
    ]
    control_gate = summary.get("control_relative_gate", {})
    if not isinstance(control_gate, dict):
        control_gate = {}
    reports = summary.get("profile_reports", [])
    passed_reports = [
        str(row.get("alias"))
        for row in reports
        if isinstance(row, dict) and row.get("static_sanity_gate_pass") is True
    ] if isinstance(reports, list) else []
    expected_seeds = (
        contract.get("split_contract", {}).get("profile_calibration_seeds")
        if contract
        else None
    )
    observed = {
        "base_tag": summary.get("base_tag"),
        "evidence_scope": summary.get("evidence_scope"),
        "gate_status": summary.get("gate_status"),
        "scientific_best_profile_selected": summary.get("scientific_best_profile_selected"),
        "selection_decision": summary.get("selection_decision"),
        "eligible_candidate_count": summary.get("eligible_candidate_count"),
        "control_gate_eligible_count": control_gate.get("eligible_candidate_count"),
        "control_gate_eligible_aliases": control_gate.get("eligible_candidate_aliases"),
        "static_audit_pass_count": summary.get("static_audit_pass_count"),
        "static_pass_aliases": passed_reports,
        "seed_values": summary.get("seed_values"),
        "forbidden_best_keys": sorted(set(root_forbidden_best_keys + nested_forbidden_best_keys)),
    }
    failures: list[str] = []
    expected_values = {
        "base_tag": "v3_profile_static_sanity_20260711b",
        "evidence_scope": "profile_calibration_debug_only",
        "gate_status": "diagnostic_only_calibration_no_unlock",
        "scientific_best_profile_selected": False,
        "selection_decision": None,
        "eligible_candidate_count": 0,
        "control_gate_eligible_count": 0,
        "control_gate_eligible_aliases": [],
        "static_audit_pass_count": 3,
    }
    for name, expected in expected_values.items():
        if observed.get(name) != expected:
            failures.append(f"{name} expected={expected!r} actual={observed.get(name)!r}")
    if observed["forbidden_best_keys"]:
        failures.append(f"forbidden best-profile output keys: {observed['forbidden_best_keys']}")
    if sorted(passed_reports) != sorted(["qd_core", "qdrl_friendly", "rl_retask_core"]):
        failures.append(f"unexpected calibration static-pass aliases: {passed_reports}")
    if expected_seeds is not None and summary.get("seed_values") != expected_seeds:
        failures.append("20260711b seed_values do not match registered calibration seeds")

    if status is None:
        failures.append("CURRENT_STATUS unavailable for artifact interpretation check")
    else:
        interpretation = status.get("latest_profile_artifact_interpretation", {})
        stage = status.get("stage_status", {})
        if not isinstance(interpretation, dict):
            interpretation = {}
        # CURRENT_STATUS may legitimately advance to a newer fresh-holdout
        # artifact.  In that case this check audits the immutable historical
        # calibration record itself, rather than requiring the active status
        # to pretend the holdout did not occur.
        if interpretation.get("base_tag") == summary.get("base_tag"):
            if interpretation.get("scientific_best_profile_selected") is not False:
                failures.append("CURRENT_STATUS must explicitly say scientific_best_profile_selected=false")
            if interpretation.get("eligible_candidate_aliases") != []:
                failures.append("CURRENT_STATUS must keep eligible_candidate_aliases empty")
            if interpretation.get("scientific_status") != "calibration_diagnostic_only_no_collection_unlock":
                failures.append("CURRENT_STATUS scientific_status does not preserve diagnostic-only scope")
            if interpretation.get("summary_schema") != summary.get("schema"):
                failures.append("CURRENT_STATUS summary_schema does not match the latest static artifact")
            actoroff = stage.get("actoroff_micro_probe", {}) if isinstance(stage, dict) else {}
            holdout = stage.get("profile_holdout_control", {}) if isinstance(stage, dict) else {}
            if not isinstance(actoroff, dict) or actoroff.get("status") != "blocked":
                failures.append("actoroff_micro_probe must remain blocked")
            if not isinstance(holdout, dict) or holdout.get("status") != "not_run":
                failures.append("fresh profile holdout/control must remain not_run")
            anti_status = str(interpretation.get("anti_greedy_status", ""))
            if "execution_failure" not in anti_status or "not_algorithm_result" not in anti_status:
                failures.append("anti-greedy return code must be classified as execution failure, not algorithm result")
    builder.add(
        "calibration_20260711b_boundary",
        not failures,
        "20260711b remains a three-pass calibration diagnostic with no selection/unlock"
        if not failures
        else "; ".join(failures),
        expected=expected_values,
        observed=observed,
    )


def _audit_plan_authority(
    builder: AuditBuilder,
    plan_paths: dict[int, Path],
    texts: dict[int, str],
    discovery_errors: list[str],
) -> None:
    builder.add(
        "active_plan_set",
        not discovery_errors,
        "exactly one active Plan00-Plan16 file is present"
        if not discovery_errors
        else "; ".join(discovery_errors),
        observed={f"Plan{index:02d}": path.name for index, path in sorted(plan_paths.items())},
    )
    plan00 = texts.get(0, "")
    plan10 = texts.get(10, "")
    authority_prefix = "\n".join(plan00.splitlines()[:35])
    authority_terms = (
        "CURRENT_STATUS.json",
        MACHINE_CONTRACT_NAME,
        "historical append-only log",
        "scripts/update_t32_current_status.py",
    )
    missing_authority = [term for term in authority_terms if term not in authority_prefix]
    builder.add(
        "plan00_authority_header",
        not missing_authority,
        "Plan00 opening defines the single authority and generated status"
        if not missing_authority
        else f"Plan00 opening is missing scoped authority terms: {missing_authority}",
        observed={"file": plan_paths.get(0).name if plan_paths.get(0) else None},
    )

    banner = "\n".join(plan10.splitlines()[:12])
    banner_terms = (
        "historical append-only log",
        "CURRENT_STATUS.json/md",
        MACHINE_CONTRACT_NAME,
        "旧 `pass/fail/best/next` 结论全部失效",
    )
    missing_banner = [term for term in banner_terms if term not in banner]
    builder.add(
        "plan10_historical_append_only_banner",
        not missing_banner,
        "Plan10 has an opening historical-only invalidation banner"
        if not missing_banner
        else f"Plan10 first 12 lines are missing banner terms: {missing_banner}",
        hits=[
            {
                "file": plan_paths.get(10).name if plan_paths.get(10) else None,
                "line": 1,
                "text": banner,
            }
        ],
    )


def _audit_active_plan_language(
    builder: AuditBuilder,
    plan_paths: dict[int, Path],
    texts: dict[int, str],
) -> dict[str, list[dict[str, Any]]]:
    active_indices = [index for index in sorted(texts) if index != 10]
    bad_hits: dict[str, list[dict[str, Any]]] = {}
    for name, patterns in BAD_PATTERNS.items():
        hits: list[dict[str, Any]] = []
        for index in active_indices:
            hits.extend(
                _matching_lines(
                    plan_paths[index],
                    texts[index],
                    patterns,
                    exclude_negated=True,
                )
            )
        bad_hits[name] = hits
    failures = [f"{name}: {len(hits)} hit(s)" for name, hits in bad_hits.items() if hits]
    builder.add(
        "active_plan_misleading_claims",
        not failures,
        "no unnegated obsolete/overclaim wording in active non-historical plans"
        if not failures
        else "; ".join(failures),
        hits=[hit for hits in bad_hits.values() for hit in hits],
    )

    validation_hits: list[dict[str, Any]] = []
    for index in active_indices:
        raw_hits = _matching_lines(
            plan_paths[index],
            texts[index],
            VALIDATION_TUNING_PATTERNS,
            exclude_negated=False,
        )
        validation_hits.extend(
            hit
            for hit in raw_hits
            if not _is_nonprescriptive_context(texts[index], int(hit["line"]))
        )
    builder.add(
        "validation64_no_development_tuning",
        not validation_hits,
        "active Plan00-16 never prescribe validation64 reward/checkpoint/profile/candidate/descriptor tuning"
        if not validation_hits
        else f"found {len(validation_hits)} unnegated validation64 tuning instruction(s)",
        hits=validation_hits,
    )
    return bad_hits


def _audit_research_direction(
    builder: AuditBuilder,
    plan00: str,
    plan16: str,
) -> None:
    """Verify the current high-level design is audited, not merely present as prose."""

    required_direction_terms = (
        "Scenario G×T",
        "Method Q×R",
        "v2b",
        "historical anchor",
        "F1+F3",
        "F4+F5",
        "F6",
        "telemetry",
        "F9",
        "detector",
        "2D 8×8",
        "matched-public-state",
    )
    missing = [term for term in required_direction_terms if term not in plan16]
    builder.add(
        "factorial_research_direction",
        not missing
        and "16_RESEARCH_DIRECTION_AND_DECISION_TREE_2026-07-11.md" in plan00,
        "Plan16 defines separate scenario and method factorials, explicit F-axis roles, archive scope and matched replay boundaries"
        if not missing
        else f"Plan16 missing direction terms: {missing}",
        observed={"missing_terms": missing},
    )


def _audit_candidate_parity(
    builder: AuditBuilder,
    plan04_path: Path | None,
    plan04: str,
    contract: dict[str, Any] | None,
) -> None:
    section_line, section = _section(plan04, r"Candidate parity")
    required_terms = (
        "初始同一 simulator/public state",
        "candidate_set_hash",
        "状态会分叉",
        "后续 candidate hashes 允许不同",
        "每次 decision",
        "selected_action_id",
        "route_hash",
        "executed_route_hash",
        "forced oracle",
    )
    missing = [term for term in required_terms if term not in section]
    equality_hits = (
        _matching_lines(plan04_path, section, FULL_EPISODE_EQUALITY_PATTERNS, exclude_negated=True)
        if plan04_path is not None
        else []
    )
    parity = contract.get("candidate_parity_contract", {}) if contract else {}
    expected_machine_values = {
        "same_state_builder_parity_required": True,
        "initial_decision_candidate_set_parity_required": True,
        "full_episode_candidate_set_hash_equality_required": False,
        "true_snapshot_clone_implemented": False,
        "forced_oracle_protocol": "matched_public_state_replay_forced_candidate_oracle",
    }
    machine_failures = [
        f"{key} expected={expected!r} actual={parity.get(key)!r}"
        for key, expected in expected_machine_values.items()
        if not isinstance(parity, dict) or parity.get(key) != expected
    ]
    expected_fields = {
        "decision_update_index",
        "candidate_set_hash",
        "selected_action_id",
        "route_hash",
        "executed_route_hash",
    }
    actual_fields = set(parity.get("per_decision_fields", [])) if isinstance(parity, dict) else set()
    if not expected_fields.issubset(actual_fields):
        machine_failures.append(f"missing per-decision fields: {sorted(expected_fields - actual_fields)}")
    expected_replay_bindings = {
        "seed",
        "configuration_sha256",
        "public_state_hash",
        "candidate_set_hash",
        "decision_update_index",
        "activation_hashes",
    }
    actual_replay_bindings = set(parity.get("required_forced_replay_bindings", [])) if isinstance(parity, dict) else set()
    if actual_replay_bindings != expected_replay_bindings:
        machine_failures.append(
            f"forced replay bindings expected={sorted(expected_replay_bindings)} "
            f"actual={sorted(actual_replay_bindings)}"
        )
    failures = []
    if section_line is None:
        failures.append("Plan04 Candidate parity section is missing")
    if missing:
        failures.append(f"Plan04 Candidate parity section is missing terms: {missing}")
    if equality_hits:
        failures.append("Plan04 contains an unnegated full-episode candidate hash equality requirement")
    failures.extend(machine_failures)
    builder.add(
        "candidate_parity_contract",
        not failures,
        "Plan04 and machine contract require initial same-state parity plus dynamic branch traces"
        if not failures
        else "; ".join(failures),
        observed={
            "section_start_line": section_line,
            "machine_contract": parity,
            "full_episode_equality_hits": equality_hits,
        },
        hits=equality_hits,
    )


def _audit_qd_order(
    builder: AuditBuilder,
    plan09_path: Path | None,
    plan09: str,
    contract: dict[str, Any] | None,
) -> None:
    headings: list[dict[str, Any]] = []
    for line_no, line in enumerate(plan09.splitlines(), start=1):
        if re.match(r"^#{1,6}\s+", line):
            headings.append({"file": plan09_path.name if plan09_path else None, "line": line_no, "text": line})
    formal_lines = [
        int(hit["line"])
        for hit in headings
        if re.search(r"Formal causality gate|正式.*因果.*gate", str(hit["text"]), re.IGNORECASE)
    ]
    c5_lines = [
        int(hit["line"])
        for hit in headings
        if re.search(r"C5.*(?:在线|online).*(?:闭环|closure)", str(hit["text"]), re.IGNORECASE)
    ]
    failures: list[str] = []
    if not formal_lines:
        failures.append("Plan09 has no formal causality gate heading")
    if not c5_lines:
        failures.append("Plan09 has no C5 online closure heading")
    if formal_lines and c5_lines and min(formal_lines) >= min(c5_lines):
        failures.append("Plan09 places C5 closure before the formal causality gate")
    gate = contract.get("gate_registry", {}).get("G_DESCRIPTOR_CAUSALITY_FORMAL", {}) if contract else {}
    if not isinstance(gate, dict) or gate.get("unlocks") != "C5_online_qd_closure":
        failures.append(
            "machine G_DESCRIPTOR_CAUSALITY_FORMAL must unlock exactly C5_online_qd_closure"
        )
    if "不得先建一个 posthoc archive" not in plan09:
        failures.append("Plan09 lacks an explicit prohibition on archive-first/posthoc selection")
    builder.add(
        "causality_before_c5_archive",
        not failures,
        "formal descriptor causality precedes C5 archive/emitter closure"
        if not failures
        else "; ".join(failures),
        observed={
            "formal_causality_heading_lines": formal_lines,
            "c5_closure_heading_lines": c5_lines,
            "formal_gate": gate,
        },
        hits=headings,
    )


def _audit_behavior_pressure(
    builder: AuditBuilder,
    plan15_path: Path | None,
    plan15: str,
    contract: dict[str, Any] | None,
    behavior: dict[str, Any] | None,
    summary: dict[str, Any] | None,
    calibration_summary: dict[str, Any] | None,
) -> None:
    failures: list[str] = []
    claim = behavior.get("claim_contract", {}) if behavior else {}
    axes = behavior.get("axes", {}) if behavior else {}
    layers = behavior.get("layers", {}) if behavior else {}
    if behavior is None:
        failures.append("behavior-pressure contract unavailable")
    else:
        if behavior.get("collective_name") != "behavior_pressure_axes_and_proxies":
            failures.append("behavior contract collective_name is not axes/proxies")
        if not isinstance(claim, dict) or claim.get("orthogonality_assumed") is not False:
            failures.append("behavior contract must set orthogonality_assumed=false")
        if not isinstance(claim, dict) or claim.get("empirical_independence_established") is not False:
            failures.append("behavior contract must set empirical_independence_established=false")
        expected_layers = {
            "environment_geometry": ["f1", "f2", "f3"],
            "runtime_coordination": ["f4", "f5", "f6"],
            "partial_observability_hard_negative": ["f7", "f8", "f9"],
        }
        observed_layers = {
            name: value.get("axis_ids") if isinstance(value, dict) else None
            for name, value in layers.items()
        } if isinstance(layers, dict) else {}
        if observed_layers != expected_layers:
            failures.append(f"behavior layers differ from the registered three-layer model: {observed_layers}")
        if set(axes) != {f"f{index}" for index in range(1, 10)}:
            failures.append(f"behavior contract axes must be exactly f1-f9, got {sorted(axes)}")
        for axis_id in ("f4", "f5", "f6"):
            axis = axes.get(axis_id, {}) if isinstance(axes, dict) else {}
            status = str(axis.get("implementation_status", "")) if isinstance(axis, dict) else ""
            static_role = str(axis.get("static_generation_role", "")) if isinstance(axis, dict) else ""
            static_semantics = str(axis.get("static_proxy_semantics", "")) if isinstance(axis, dict) else ""
            if (
                axis.get("mechanism_claim_requires_runtime") is not True
                or "not_mechanism_evidence" not in static_role
                or static_semantics != "static_correlate_only_not_runtime_mechanism_evidence"
            ):
                failures.append(f"{axis_id} must be a static correlate requiring runtime mechanism evidence")
            if not axis.get("required_runtime_evidence"):
                failures.append(f"{axis_id} lacks required_runtime_evidence")
        f2 = axes.get("f2", {}) if isinstance(axes, dict) else {}
        f2_status = str(f2.get("implementation_status", ""))
        f2_count = f2.get("historical_calibration_tag_count")
        if "historical_support_zero" not in f2_status and f2_count != 0:
            failures.append("F2 contract does not record current support zero")
        if "diagnostic" not in str(f2.get("static_generation_role", "")):
            failures.append("F2 contract does not keep F2 diagnostic until nonzero support")

    required_plan15_terms = (
        "behavior-pressure axes/proxies",
        "不是九个独立、正交",
        "F4–F6",
        "runtime intervention",
        "F2",
        "tag count 为 0",
        "只做 diagnostic",
        "operationally motivated",
        "not empirically calibrated",
    )
    missing_plan15 = [term for term in required_plan15_terms if term not in plan15]
    if missing_plan15:
        failures.append(f"Plan15 is missing scoped pressure/realism boundaries: {missing_plan15}")
    # F2=0 is a historical-calibration boundary, not a requirement on the
    # active GxT holdout (where F2 remains diagnostic and may be present).
    if calibration_summary:
        f2_counts = []
        for row in calibration_summary.get("profile_reports", []):
            if not isinstance(row, dict) or row.get("artifact_status") != "present":
                continue
            totals = row.get("component_totals", {})
            if isinstance(totals, dict) and "f2_opening_los" in totals:
                f2_counts.append({"alias": row.get("alias"), "count": totals["f2_opening_los"]})
        if not f2_counts or any(row["count"] != 0 for row in f2_counts):
            failures.append(f"latest calibration F2 counts are missing or nonzero: {f2_counts}")
    else:
        f2_counts = []
        failures.append("historical calibration summary unavailable for F2 activation check")

    machine_claims = contract.get("claim_boundaries", []) if contract else []
    if not any("not nine proven orthogonal" in str(value) for value in machine_claims):
        failures.append("machine claim boundaries lack the non-orthogonal F1-F9 boundary")
    if not any(
        "F2" in str(value)
        and "support is zero" in str(value)
        and "performance is not established" in str(value)
        for value in machine_claims
    ):
        failures.append("machine claim boundaries lack the F2=0 boundary")
    builder.add(
        "behavior_pressure_proxy_runtime_boundary",
        not failures,
        "F1-F9 are three related proxy layers; F4-F6 require runtime evidence and F2 remains zero/diagnostic"
        if not failures
        else "; ".join(failures),
        observed={
            "plan15": plan15_path.name if plan15_path else None,
            "claim_contract": claim,
            "f2_calibration_counts": f2_counts,
        },
    )


def _audit_external_baselines(
    builder: AuditBuilder,
    plan06_path: Path | None,
    plan06: str,
    contract: dict[str, Any] | None,
) -> None:
    external = contract.get("external_baseline_contract", {}) if contract else {}
    failures: list[str] = []
    if not isinstance(external, dict):
        failures.append("machine external_baseline_contract is missing")
        external = {}
    if external.get("early_phase") != "Phase03 executable adapter smoke and fidelity classification":
        failures.append("external early_phase must be Phase03 executable adapter smoke/fidelity")
    if external.get("formal_phase") != "Phase06 same-contract rows after Phase03/C5 gates":
        failures.append("external formal_phase must reserve same-contract rows for Phase06")
    methods = external.get("methods", {})
    required_classes = {
        "MARVEL": "local_source_mirror_present_official_provenance_unverified_adapter_required",
        "DARE": "local_source_mirror_present_official_provenance_unverified_adapter_required",
        "QDAC": "source_present_task_mismatch_not_direct_baseline",
        "SAREnv": "realism_and_metric_control_not_policy_baseline",
        "FUEL": "official_code_not_local_style_baseline_only",
        "RACER": "official_code_not_local_style_baseline_only",
    }
    for method, expected in required_classes.items():
        record = methods.get(method, {}) if isinstance(methods, dict) else {}
        if not isinstance(record, dict) or record.get("classification") != expected:
            failures.append(
                f"{method} classification expected={expected!r} actual={record.get('classification')!r}"
            )
    required_plan_terms = (
        "Phase03 readiness track",
        "executable import/unit/dry-run smoke",
        "fidelity classification",
        "Formal freeze / Phase05 track",
        "MARVEL-reduced-adapter",
        "DARE-inspired source",
        "style baseline",
        "formal-ready external baseline 数为 0",
        "不得用 diagnostic 补位",
        "不得在看过 Phase05 结果后追加",
    )
    missing_plan = [term for term in required_plan_terms if term not in plan06]
    if missing_plan:
        failures.append(f"Plan06 is missing scoped readiness/fidelity terms: {missing_plan}")
    builder.add(
        "external_fidelity_and_early_adapter",
        not failures,
        "external adapters receive Phase03 executable/fidelity smoke and, only if formal-ready before freeze, enter the same Phase05 paired blocks"
        if not failures
        else "; ".join(failures),
        observed={"file": plan06_path.name if plan06_path else None, "contract": external},
    )


def _audit_registry_contracts(
    builder: AuditBuilder,
    plan00: str,
    plan05: str,
    contract: dict[str, Any] | None,
) -> None:
    failures: list[str] = []
    gate_registry = contract.get("gate_registry", {}) if contract else {}
    missing_gates = sorted(REQUIRED_GATE_IDS - set(gate_registry)) if isinstance(gate_registry, dict) else sorted(REQUIRED_GATE_IDS)
    if missing_gates:
        failures.append(f"gate_registry missing IDs: {missing_gates}")
    resource = contract.get("resource_contract", {}) if contract else {}
    resource_expected = {
        "maximum_parallel_isaac_processes": 4,
        "maximum_retries_per_row": 1,
        "actoroff_micro_row_cap": 8,
        "descriptor_causality_formal_row_count": 192,
        "formal_method_count": 9,
        "formal_rows_per_method_validation_plus_blind": 192,
        "formal_validation_and_blind_native_row_cap": 1728,
        "formal_total_live_row_cap_before_new_preregistration": 2048,
        "pilot_timing_required_before_formal_scale": True,
        "storage_manifest_required_before_formal_scale": True,
    }
    for key, expected in resource_expected.items():
        actual = resource.get(key) if isinstance(resource, dict) else None
        if actual != expected:
            failures.append(f"resource_contract.{key} expected={expected!r} actual={actual!r}")
    split = contract.get("split_contract", {}) if contract else {}
    validation = split.get("validation_partition", {}) if isinstance(split, dict) else {}
    validation_expected = {
        "maximum_gate_uses_per_study_claim_family": 1,
        "version_bump_does_not_reset_study_claim_family_use": True,
        "codesign_must_be_frozen_before_first_open": True,
    }
    for key, expected in validation_expected.items():
        actual = validation.get(key) if isinstance(validation, dict) else None
        if actual != expected:
            failures.append(f"validation_partition.{key} expected={expected!r} actual={actual!r}")
    if "stop_or_permanently_downgrade" not in str(
        validation.get("failure_policy", "") if isinstance(validation, dict) else ""
    ):
        failures.append("validation64 failure policy must stop or permanently downgrade the claim family")
    prereg = contract.get("preregistration_contract", {}) if contract else {}
    if not isinstance(prereg, dict) or prereg.get("validation64_study_claim_family_use_cap") != 1:
        failures.append("preregistration validation64 study/claim-family use cap must be one")
    if not isinstance(prereg, dict) or prereg.get("validation64_version_bump_reset_allowed") is not False:
        failures.append("version bump must not reset validation64 study/claim-family use")
    codesign = contract.get("codesign_contract", {}) if contract else {}
    if not isinstance(codesign, dict) or codesign.get("maximum_rounds_before_freeze_or_downgrade") != 2:
        failures.append("codesign_contract must cap co-design at two rounds")
    for key in ("allowed_knobs", "forbidden_inputs", "required_after_change"):
        if not isinstance(codesign, dict) or not codesign.get(key):
            failures.append(f"codesign_contract.{key} must be non-empty")
    if not isinstance(codesign, dict) or "remove RL-main" not in str(codesign.get("downgrade_rule", "")):
        failures.append("codesign_contract needs an explicit permanent claim downgrade rule")

    plan00_terms = ("gate_registry", "资源", "co-design", "两轮", "pilot wall time")
    missing_plan00 = [term for term in plan00_terms if term not in plan00]
    if missing_plan00:
        failures.append(f"Plan00 lacks unified gate/resource/co-design terms: {missing_plan00}")
    plan05_terms = (
        "所有阈值、seed、方法集和资源上限从机器实验注册表读取",
        "sequential-look rule",
        "Holm",
        "planned row count",
        "所有 pass/fail 从统一 `gate_registry` 生成",
    )
    missing_plan05 = [term for term in plan05_terms if term not in plan05]
    if missing_plan05:
        failures.append(f"Plan05 lacks centralized statistical/resource preregistration: {missing_plan05}")
    builder.add(
        "unified_gate_resource_codesign_registry",
        not failures,
        "gate thresholds, resources and bounded co-design are centralized and preregistered"
        if not failures
        else "; ".join(failures),
        observed={
            "gate_ids": sorted(gate_registry) if isinstance(gate_registry, dict) else [],
            "resource_contract": resource,
            "codesign_contract": codesign,
        },
    )


def _audit_minimal_required_rerun_and_reuse_equivalence_audit(
    builder: AuditBuilder,
    project_root: Path,
    plan14_path: Path | None,
    plan14: str,
    contract: dict[str, Any] | None,
) -> None:
    failures: list[str] = []
    required_terms = (
        "minimal required rerun",
        "reuse_equivalence_audit=pass",
        "scripts/audit_t32_reuse_equivalence.py",
        "scripts/audit_t32_experiment_integrity.py",
        "cannot mix old/new versions in one formal table",
    )
    missing_terms = [term for term in required_terms if term not in plan14]
    if missing_terms:
        failures.append(f"Plan14 is missing scoped rerun/reuse terms: {missing_terms}")
    required_after_change = (
        contract.get("codesign_contract", {}).get("required_after_change", [])
        if contract
        else []
    )
    if not any(
        "reuse equivalence audit" in str(value).lower()
        and "minimal required rerun" in str(value).lower()
        for value in required_after_change
    ):
        failures.append(
            "codesign_contract.required_after_change must require reuse equivalence audit or minimal required rerun"
        )
    scripts = {
        "audit_t32_reuse_equivalence.py": project_root / "scripts" / "audit_t32_reuse_equivalence.py",
        "audit_t32_experiment_integrity.py": project_root / "scripts" / "audit_t32_experiment_integrity.py",
    }
    missing_scripts = [name for name, path in scripts.items() if not path.is_file()]
    if missing_scripts:
        failures.append(f"required audit scripts are missing: {missing_scripts}")
    builder.add(
        "minimal_required_rerun_and_reuse_equivalence_audit",
        not failures,
        "Plan14, machine contract and executable audits enforce scoped rerun/reuse"
        if not failures
        else "; ".join(failures),
        observed={
            "file": plan14_path.name if plan14_path else None,
            "required_after_change": required_after_change,
            "scripts": {name: str(path) for name, path in scripts.items()},
        },
    )


def _audit_pitfall_registry(
    builder: AuditBuilder,
    project_root: Path,
    status: dict[str, Any] | None,
    plan08: str,
) -> dict[str, Any]:
    source = status.get("sources", {}).get("historical_pitfall_registry", {}) if status else {}
    path_value = source.get("path") if isinstance(source, dict) else None
    path = _resolve(project_root, path_value) if path_value else None
    failures: list[str] = []
    registry: dict[str, Any] | None = None
    if path is None:
        failures.append("CURRENT_STATUS has no historical_pitfall_registry source")
    else:
        try:
            registry = _load_json(path)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            failures.append(f"cannot parse historical pitfall registry: {exc}")
    rows = registry.get("root_cause_classes", []) if registry else []
    normalized_ids: set[str] = set()
    incomplete: list[str] = []
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict):
                incomplete.append(repr(row))
                continue
            raw_id = str(row.get("id", ""))
            match = re.match(r"^(P\d{2})(?:_|$)", raw_id)
            if match:
                normalized_ids.add(match.group(1))
            if not raw_id or not str(row.get("failure", "")).strip() or not str(row.get("required_control", "")).strip():
                incomplete.append(raw_id or repr(row))
    else:
        failures.append("historical root_cause_classes must be a list")
    missing = sorted(EXPECTED_PITFALL_IDS - normalized_ids)
    extras = sorted(normalized_ids - EXPECTED_PITFALL_IDS)
    if missing or extras:
        failures.append(f"pitfall IDs missing={missing} extras={extras}")
    if incomplete:
        failures.append(f"pitfall rows missing id/failure/control: {incomplete}")
    if "P01–P31" not in plan08 or "完整机器清单" not in plan08:
        failures.append("Plan08 must explicitly delegate the complete P01-P31 list to the registry")
    builder.add(
        "historical_pitfall_registry_coverage",
        not failures,
        "structured P01-P31 registry has a failure and required control for every pitfall"
        if not failures
        else "; ".join(failures),
        observed={"path": str(path) if path else None, "ids": sorted(normalized_ids)},
    )
    # Compatibility field; unlike the old implementation, this is registry-derived.
    return {
        "source": str(path) if path else None,
        "expected_ids": sorted(EXPECTED_PITFALL_IDS),
        "observed_ids": sorted(normalized_ids),
        "complete": not failures,
    }


def audit(plan_dir: Path) -> dict[str, Any]:
    # The historical numbered-plan audit remains available only for an
    # explicitly different plan directory. The canonical directory delegates
    # to the low-coupling active authority and never scans inactive prose.
    if (
        plan_dir.resolve() == PLAN_DIR.resolve()
        and (plan_dir / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json").is_file()
    ):
        from scripts.audit_t32_active_authority_consistency import audit as audit_active

        report = audit_active()
        report["compatibility_schema"] = COMPATIBILITY_SCHEMA
        report["legacy_numbered_plan_semantics_checked"] = False
        report["retired_scope"] = (
            "Inactive numbered plans are hash-bound provenance only and are not current audit inputs."
        )
        return report

    project_root = plan_dir.parent
    builder = AuditBuilder()

    plan_paths, discovery_errors = _active_plan_files(plan_dir)
    texts: dict[int, str] = {}
    encoding_hits: list[dict[str, Any]] = []
    for index, path in sorted(plan_paths.items()):
        try:
            text = _read(path)
        except (OSError, UnicodeError) as exc:
            discovery_errors.append(f"{path.name}: invalid UTF-8/unreadable: {exc}")
            continue
        texts[index] = text
        for marker in ("\ufffd", "锛", "銆", "鈥"):
            for hit in _line_hits(path, text, re.escape(marker)):
                encoding_hits.append(hit)
    builder.add(
        "active_plan_utf8_integrity",
        not encoding_hits and len(texts) == len(plan_paths),
        "active plans are strict UTF-8 without common mojibake markers"
        if not encoding_hits and len(texts) == len(plan_paths)
        else f"found {len(encoding_hits)} mojibake/replacement hit(s) or unreadable plans",
        hits=encoding_hits,
    )

    status_path = plan_dir / STATUS_NAME
    contract_path = plan_dir / MACHINE_CONTRACT_NAME
    status = _load_required_json(builder, "current_status_json", status_path)
    contract = _load_required_json(builder, "machine_contract_json", contract_path)

    summary_path: Path | None = None
    if contract:
        summary_value = contract.get("artifacts", {}).get("latest_profile_static_summary")
        if isinstance(summary_value, str) and summary_value.strip():
            summary_path = _resolve(project_root, summary_value)
    if summary_path is None and status:
        source = status.get("sources", {}).get("latest_profile_static_summary", {})
        if isinstance(source, dict) and str(source.get("path", "")).strip():
            summary_path = _resolve(project_root, str(source["path"]))
    summary = (
        _load_required_json(builder, "latest_static_summary_json", summary_path)
        if summary_path is not None
        else None
    )
    calibration_summary = _load_required_json(
        builder, "historical_calibration_summary_json", HISTORICAL_CALIBRATION_SUMMARY
    )
    if summary_path is None:
        builder.add(
            "latest_static_summary_json",
            False,
            "no latest static summary path in machine contract or CURRENT_STATUS",
        )

    behavior_path: Path | None = None
    if contract:
        behavior_value = contract.get("authority", {}).get("behavior_pressure_contract")
        if isinstance(behavior_value, str) and behavior_value.strip():
            behavior_path = _resolve(project_root, behavior_value)
    if behavior_path is None:
        candidate = plan_dir / BEHAVIOR_CONTRACT_NAME
        if candidate.is_file():
            behavior_path = candidate
    behavior = (
        _load_required_json(builder, "behavior_pressure_contract_json", behavior_path)
        if behavior_path is not None
        else None
    )
    if behavior_path is None:
        builder.add(
            "behavior_pressure_contract_json",
            False,
            "machine contract does not resolve a behavior-pressure contract",
        )

    _audit_status_sources(builder, project_root, status)
    _audit_c2b_execution_progress_status(builder, status, contract_path)
    _audit_fresh_static_binding_status(builder, status)
    _audit_contract_binding(builder, contract_path, status, contract, summary)
    _audit_calibration_summary(builder, status, contract, calibration_summary)
    _audit_plan_authority(builder, plan_paths, texts, discovery_errors)
    bad_hits = _audit_active_plan_language(builder, plan_paths, texts)
    _audit_research_direction(builder, texts.get(0, ""), texts.get(16, ""))
    _audit_candidate_parity(builder, plan_paths.get(4), texts.get(4, ""), contract)
    _audit_qd_order(builder, plan_paths.get(9), texts.get(9, ""), contract)
    _audit_qd_archive_score_semantics(builder, project_root)
    _audit_behavior_pressure(
        builder,
        plan_paths.get(15),
        texts.get(15, ""),
        contract,
        behavior,
        summary,
        calibration_summary,
    )
    _audit_external_baselines(builder, plan_paths.get(6), texts.get(6, ""), contract)
    _audit_registry_contracts(builder, texts.get(0, ""), texts.get(5, ""), contract)
    _audit_minimal_required_rerun_and_reuse_equivalence_audit(
        builder,
        project_root,
        plan_paths.get(14),
        texts.get(14, ""),
        contract,
    )
    pitfall_coverage = _audit_pitfall_registry(
        builder,
        project_root,
        status,
        texts.get(8, ""),
    )

    return {
        "schema": SCHEMA,
        "compatibility_schema": COMPATIBILITY_SCHEMA,
        "plan_dir": str(plan_dir),
        "active_plan_file_count": len(plan_paths),
        "passed": not builder.errors,
        "error_count": len(builder.errors),
        "errors": builder.errors,
        "checks": builder.checks,
        "bad_hits": bad_hits,
        # Compatibility name retained, now backed by the structured P01-P31 registry.
        "historical_pitfall_token_coverage": pitfall_coverage,
        "claim_boundary": [
            "This is a contract/plan consistency audit, not performance evidence.",
            "A passing static calibration check does not select a best profile or unlock collection.",
            "The audit checks specified authority files and scoped plan sections; it does not accept a token found anywhere.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", default=str(PLAN_DIR))
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    plan_dir = Path(args.plan_dir)
    if not plan_dir.is_absolute():
        plan_dir = ROOT / plan_dir
    report = audit(plan_dir)
    # ASCII escaping keeps the machine-readable report portable on Windows
    # consoles whose active code page cannot encode all UTF-8 plan text.
    text = json.dumps(
        report,
        indent=2,
        sort_keys=True,
        ensure_ascii=True,
        allow_nan=False,
    )
    if str(args.output).strip():
        output = Path(args.output)
        if not output.is_absolute():
            output = ROOT / output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if bool(report["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
