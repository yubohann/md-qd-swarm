"""Static baseline-leakage audit for MARVEL O/P/Q.

The audit checks configs and optional replay JSONL files for the main fairness
rule: weak baselines must not receive OPQ-private descriptor targets, OPQ actor
internals, official future metrics, or post-hoc realized descriptors as policy
inputs.  It does not run baselines or start MARVEL workers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


WEAK_BASELINES = {"random", "sobol", "baseline", "local_bridge", "local_bridge_diagnostic"}
DESCRIPTOR_CONDITIONED_BASELINES = {"dcrl", "dcg_map_elites", "qdac_style"}
PRIVATE_INPUT_KEYS = {
    "desc_prime",
    "descriptor_prime",
    "archive_cell_target",
    "target_descriptor",
    "realized_descriptor_step",
    "realized_descriptor_episode",
    "landing_error",
    "landing_error_by_dimension",
    "desc_ablation_effect",
    "policy_embedding_contract",
    "official_logp_prefix",
    "candidate_logp_prefix",
    "opq_actor_state",
    "opq_route_logits",
}
POST_HOC_METRIC_KEYS = {
    "official_metrics_episode",
    "official_quality",
    "official_descriptor",
    "official_cell_id",
    "explored_rate_history",
    "overlap_ratio_history",
    "length_history",
}


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_baseline_leakage")
    parser.add_argument("--replay-jsonl", action="append", default=[], help="Optional existing replay JSONL to inspect.")
    parser.add_argument("--config-dir", default="configs/algorithms")
    parser.add_argument("--strict", action="store_true")
    return parser


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _scan_config(path: Path) -> list[dict[str, Any]]:
    text = _read_text(path)
    lower = text.lower()
    findings: list[dict[str, Any]] = []
    is_weak_like = any(name in path.name.lower() for name in ("random", "sobol", "local_bridge", "baseline"))
    if not is_weak_like:
        return findings
    for key in sorted(PRIVATE_INPUT_KEYS | POST_HOC_METRIC_KEYS):
        if key.lower() in lower:
            findings.append(
                {
                    "path": str(path),
                    "kind": "config_private_key_reference",
                    "baseline_type": "weak_like",
                    "key": key,
                    "severity": "error",
                }
            )
    return findings


def _route_id(row: Mapping[str, Any]) -> str:
    for key in ("route_id", "route", "algorithm", "method"):
        value = row.get(key)
        if value is not None:
            return str(value)
    return ""


def _policy_input_keys(row: Mapping[str, Any]) -> set[str]:
    explicit = row.get("policy_input_keys")
    if isinstance(explicit, list):
        return {str(item) for item in explicit}
    inputs = row.get("policy_inputs")
    if isinstance(inputs, dict):
        return {str(key) for key in inputs.keys()}
    observation = row.get("observation")
    if isinstance(observation, dict):
        return {str(key) for key in observation.keys()}
    return set()


def _scan_row(row: Mapping[str, Any], *, path: Path, index: int) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    route = _route_id(row).lower()
    weak = route in WEAK_BASELINES or any(item in route for item in ("random", "sobol"))
    descriptor_conditioned = route in DESCRIPTOR_CONDITIONED_BASELINES
    private_keys_present = sorted(key for key in PRIVATE_INPUT_KEYS if key in row)
    posthoc_present = sorted(key for key in POST_HOC_METRIC_KEYS if key in row)
    policy_inputs = _policy_input_keys(row)
    private_policy_inputs = sorted((PRIVATE_INPUT_KEYS | POST_HOC_METRIC_KEYS) & policy_inputs)

    if weak and private_keys_present:
        findings.append(
            {
                "path": str(path),
                "index": index,
                "route": route,
                "kind": "weak_baseline_record_contains_private_metadata",
                "keys": private_keys_present,
                "severity": "warning",
            }
        )
    if weak and private_policy_inputs:
        findings.append(
            {
                "path": str(path),
                "index": index,
                "route": route,
                "kind": "weak_baseline_policy_inputs_contain_private_or_posthoc_fields",
                "keys": private_policy_inputs,
                "severity": "error",
            }
        )
    if weak and bool(row.get("baseline_leakage_flag", False)):
        findings.append(
            {
                "path": str(path),
                "index": index,
                "route": route,
                "kind": "weak_baseline_leakage_flag_true",
                "severity": "error",
            }
        )
    if weak and posthoc_present and any(key in policy_inputs for key in posthoc_present):
        findings.append(
            {
                "path": str(path),
                "index": index,
                "route": route,
                "kind": "weak_baseline_policy_uses_posthoc_official_metrics",
                "keys": posthoc_present,
                "severity": "error",
            }
        )
    if descriptor_conditioned and private_keys_present:
        findings.append(
            {
                "path": str(path),
                "index": index,
                "route": route,
                "kind": "descriptor_conditioned_baseline_declared_private_fields",
                "keys": private_keys_present,
                "severity": "info",
            }
        )
    return findings


def _scan_jsonl(path: Path) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    route_counts: dict[str, int] = {}
    row_count = 0
    if not path.is_file():
        return {"path": str(path), "exists": False, "row_count": 0, "route_counts": {}, "findings": []}
    for index, line in enumerate(_read_text(path).splitlines()):
        line = line.strip()
        if not line:
            continue
        row_count += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            findings.append({"path": str(path), "index": index, "kind": "json_decode_error", "error": str(exc), "severity": "error"})
            continue
        if not isinstance(row, dict):
            continue
        route = _route_id(row)
        route_counts[route] = route_counts.get(route, 0) + 1
        findings.extend(_scan_row(row, path=path, index=index))
    return {
        "path": str(path),
        "exists": True,
        "row_count": row_count,
        "route_counts": route_counts,
        "findings": findings,
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# MARVEL OPQ Baseline Leakage Audit",
        "",
        f"OK: `{report['ok']}`",
        f"experiments started: `{report['experiments_started']}`",
        f"training started: `{report['training_started']}`",
        f"official rollouts started: `{report['official_rollouts_started']}`",
        f"error count: `{report['error_count']}`",
        "",
        "## Findings",
        "",
    ]
    if not report["findings"]:
        lines.append("No leakage findings in scanned configs/replay files.")
    for finding in report["findings"][:200]:
        lines.append(
            f"- `{finding.get('severity')}` `{finding.get('kind')}` path=`{finding.get('path')}` route=`{finding.get('route', '')}` keys=`{finding.get('keys', finding.get('key', ''))}`"
        )
    lines.extend(
        [
            "",
            "## Fairness Rule",
            "",
            "```text",
            "Weak baselines cannot read desc_prime, OPQ actor internals, target descriptors, or post-hoc official metrics.",
            "Descriptor-conditioned baselines must be declared as such and compared in the strong-baseline group.",
            "```",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    config_dir = Path(args.config_dir)
    if not config_dir.is_absolute():
        config_dir = root / config_dir
    config_findings: list[dict[str, Any]] = []
    if config_dir.is_dir():
        for path in sorted(config_dir.glob("*.yaml")):
            config_findings.extend(_scan_config(path))

    replay_reports = []
    for replay in args.replay_jsonl:
        path = Path(replay)
        if not path.is_absolute():
            path = root / path
        replay_reports.append(_scan_jsonl(path))

    findings = list(config_findings)
    for replay_report in replay_reports:
        findings.extend(replay_report["findings"])
    errors = [finding for finding in findings if finding.get("severity") == "error"]
    report = {
        "schema": "md_qd_swarm_marvel_opq_baseline_leakage_audit_v1",
        "experiments_started": False,
        "training_started": False,
        "official_rollouts_started": False,
        "weak_baselines": sorted(WEAK_BASELINES),
        "descriptor_conditioned_baselines": sorted(DESCRIPTOR_CONDITIONED_BASELINES),
        "private_input_keys": sorted(PRIVATE_INPUT_KEYS),
        "post_hoc_metric_keys": sorted(POST_HOC_METRIC_KEYS),
        "config_dir": str(config_dir),
        "config_findings_count": len(config_findings),
        "replay_reports": replay_reports,
        "findings": findings,
        "error_count": len(errors),
        "ok": len(errors) == 0,
    }
    json_path = output_dir / "marvel_opq_baseline_leakage_audit.json"
    md_path = output_dir / "marvel_opq_baseline_leakage_audit.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    _write_markdown(md_path, report)
    print(json.dumps({"output_dir": str(output_dir), "ok": report["ok"], "error_count": report["error_count"]}, indent=2, ensure_ascii=False))
    return 0 if report["ok"] or not args.strict else 1


if __name__ == "__main__":
    raise SystemExit(main())
