"""Audit T32 experiment artifacts for contract/version drift.

This is a lightweight preflight check before retraining or assembling paper
tables.  It is intentionally conservative: a failed check means "do not use
these artifacts for a formal claim until the mismatch is explained", not
"the algorithm is bad".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
OLD_CANDIDATE_FEATURE_DIMS = {68, 85, 93, 103}
SPLIT_TOKENS = {
    "train": ("train256", "train128", "train64"),
    "validation": ("validation64", "validation32", "validation16", "validation"),
    "blind": ("blind128", "blind64", "blind32", "blind"),
}
MANIFEST_KEYS = (
    "manifest_version",
    "formal_manifest_version",
    "target_manifest_version",
    "target_manifest_name",
    "target_manifest_root",
    "manifest_root",
    "target_manifest",
)
METHOD_KEYS = ("method", "method_name", "selector", "policy_name", "baseline", "baseline_name")
FEATURE_DIM_KEYS = ("candidate_feature_dim", "feature_dim")
DEFAULT_RL_HEADROOM_GAP = 0.15


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = ROOT / path
    return path


def _iter_files(paths: Iterable[Path]) -> list[Path]:
    out: list[Path] = []
    for path in paths:
        if path.is_dir():
            for pattern in ("*.json", "*.jsonl"):
                out.extend(sorted(item for item in path.rglob(pattern) if item.is_file()))
        elif path.is_file():
            out.append(path)
    return sorted(set(out))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_jsonl(path: Path, *, max_rows: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            if 0 <= int(max_rows) <= len(rows):
                break
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            rows.append(row)
    return rows


def _walk_values(obj: Any) -> Iterable[Any]:
    yield obj
    if isinstance(obj, dict):
        for value in obj.values():
            yield from _walk_values(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _walk_values(value)


def _collect_key_values(obj: Any, keys: tuple[str, ...]) -> list[Any]:
    values: list[Any] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key) in keys:
                values.append(value)
            values.extend(_collect_key_values(value, keys))
    elif isinstance(obj, list):
        for value in obj:
            values.extend(_collect_key_values(value, keys))
    return values


def _collect_split_strings(obj: Any, *, parent_key: str = "") -> list[str]:
    values: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            key_text = str(key).lower()
            if any(token in key_text for token in ("path", "root", "input", "dataset", "manifest", "file", "dir", "jsonl")):
                if isinstance(value, (str, int, float, bool)) or value is None:
                    values.append(str(value))
                else:
                    try:
                        values.append(json.dumps(value, ensure_ascii=True, sort_keys=True))
                    except TypeError:
                        values.append(str(value))
            values.extend(_collect_split_strings(value, parent_key=key_text))
    elif isinstance(obj, list):
        for value in obj:
            values.extend(_collect_split_strings(value, parent_key=parent_key))
    elif isinstance(obj, str) and parent_key:
        if any(token in parent_key for token in ("path", "root", "input", "dataset", "manifest", "file", "dir", "jsonl")):
            values.append(obj)
    return values


def _split_hits(path: Path, payload: Any | None = None) -> set[str]:
    haystack = str(path).lower()
    if payload is not None:
        # Do not scan every JSON string: normal training reports often contain
        # validation metrics.  Split contamination is about inputs/manifests.
        haystack += "\n" + "\n".join(_collect_split_strings(payload)).lower()
    hits: set[str] = set()
    for split, tokens in SPLIT_TOKENS.items():
        if any(token in haystack for token in tokens):
            hits.add(split)
    return hits


def _candidate_sources(candidate: dict[str, Any]) -> set[str]:
    return {str(value) for value in list(candidate.get("candidate_sources") or [])}


def _candidate_rl_headroom_count(candidates: list[dict[str, Any]], *, min_gap: float) -> int:
    count = 0
    for candidate in candidates:
        gap = float(candidate.get("heuristic_default_score_gap", 0.0) or 0.0)
        is_opportunity = bool(candidate.get("rl_opportunity_candidate", False)) or bool(
            _candidate_sources(candidate).intersection(
                {
                    "sector_altitude_debt",
                    "far_tail_sparse",
                    "post_confirm_debt",
                    "descriptor_cell_ranker_candidate",
                    "graph_attention_candidate",
                    "diffusion_route_proposal",
                }
            )
        )
        count += int(is_opportunity and gap >= float(min_gap))
    return int(count)


def _candidate_has_conservative_source(candidate: dict[str, Any]) -> bool:
    if "candidate_has_conservative_source" in candidate:
        return bool(candidate.get("candidate_has_conservative_source", False))
    return bool(
        _candidate_sources(candidate).intersection(
            {
                "continue_current_route",
                "nearest_frontier",
                "frontier_utility",
                "spread_balance",
                "route_continuity",
            }
        )
    )


def _boolish(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def audit(
    paths: list[Path],
    *,
    expected_candidate_feature_dim: int,
    max_jsonl_rows: int,
    train_only: bool,
    require_candidate_pool_v2: bool,
    require_fixed_strong_default: bool,
    require_training_eligible_labels: bool,
    require_single_manifest_version: bool,
    required_methods: set[str],
    min_rl_headroom_rows: int,
    min_heuristic_default_conservative_rate: float,
) -> dict[str, Any]:
    files = _iter_files(paths)
    errors: list[str] = []
    warnings: list[str] = []
    feature_dims: set[int] = set()
    old_feature_dims: set[int] = set()
    split_hits: set[str] = set()
    manifest_values: set[str] = set()
    methods_present: set[str] = set()
    json_files_scanned = 0
    jsonl_files_scanned = 0
    candidate_decision_rows = 0
    candidate_pool_v2_rows = 0
    diagnostic_label_rows = 0
    non_training_eligible_label_rows = 0
    hidden_leak_rows = 0
    bad_feature_length_rows = 0
    non_fixed_default_rows = 0
    no_opportunity_rows = 0
    no_hard_negative_rows = 0
    rl_headroom_rows = 0
    heuristic_default_conservative_count = 0

    for path in files:
        suffix = path.suffix.lower()
        try:
            if suffix == ".jsonl":
                jsonl_files_scanned += 1
                rows = _read_jsonl(path, max_rows=int(max_jsonl_rows))
                split_hits.update(_split_hits(path, rows))
                for row_index, row in enumerate(rows, start=1):
                    for value in _collect_key_values(row, FEATURE_DIM_KEYS):
                        try:
                            dim = int(value)
                        except (TypeError, ValueError):
                            continue
                        feature_dims.add(dim)
                        if dim in OLD_CANDIDATE_FEATURE_DIMS:
                            old_feature_dims.add(dim)
                    for value in _collect_key_values(row, MANIFEST_KEYS):
                        if value not in (None, ""):
                            manifest_values.add(str(value))
                    for value in _collect_key_values(row, METHOD_KEYS):
                        if value not in (None, ""):
                            methods_present.add(str(value))

                    candidates = row.get("candidate_actions")
                    if isinstance(candidates, list) and candidates:
                        candidate_decision_rows += 1
                        dim = int(row.get("candidate_feature_dim", 0) or 0)
                        if dim != int(expected_candidate_feature_dim):
                            errors.append(
                                f"{path}:{row_index} candidate_feature_dim={dim}, expected {expected_candidate_feature_dim}"
                            )
                        opportunity_count = 0
                        hard_negative_count = 0
                        for candidate in candidates:
                            if not isinstance(candidate, dict):
                                continue
                            feature = list(candidate.get("candidate_feature") or candidate.get("features") or [])
                            if dim > 0 and len(feature) != dim:
                                bad_feature_length_rows += 1
                            sources = _candidate_sources(candidate)
                            opportunity_count += int(
                                _boolish(candidate.get("rl_opportunity_candidate", False))
                                or bool(
                                    sources.intersection(
                                        {
                                            "sector_altitude_debt",
                                            "far_tail_sparse",
                                            "post_confirm_debt",
                                            "descriptor_cell_ranker_candidate",
                                            "graph_attention_candidate",
                                            "diffusion_route_proposal",
                                        }
                                    )
                                )
                            )
                            hard_negative_count += int(
                                _boolish(candidate.get("hard_negative_candidate", False))
                                or "myopic_confusable_candidate" in sources
                            )
                        if opportunity_count > 0 or hard_negative_count > 0:
                            candidate_pool_v2_rows += 1
                        if require_candidate_pool_v2 and opportunity_count <= 0:
                            no_opportunity_rows += 1
                        if require_candidate_pool_v2 and hard_negative_count <= 0:
                            no_hard_negative_rows += 1
                        rl_headroom_count = int(row.get("rl_headroom_candidate_count", -1) or -1)
                        if rl_headroom_count < 0:
                            rl_headroom_count = _candidate_rl_headroom_count(
                                candidates,
                                min_gap=float(row.get("rl_headroom_gap_threshold", DEFAULT_RL_HEADROOM_GAP) or DEFAULT_RL_HEADROOM_GAP),
                            )
                        if rl_headroom_count > 0:
                            rl_headroom_rows += 1
                        policy = str(row.get("heuristic_default_policy") or row.get("candidate_action_heuristic_default_policy") or "")
                        if not policy:
                            candidate_policies = {
                                str(candidate.get("heuristic_default_policy", ""))
                                for candidate in candidates
                                if isinstance(candidate, dict) and str(candidate.get("heuristic_default_policy", "")).strip()
                            }
                            if len(candidate_policies) == 1:
                                policy = next(iter(candidate_policies))
                        if require_fixed_strong_default and policy != "fixed_strong_default":
                            non_fixed_default_rows += 1
                        heuristic_default_has_conservative_source = bool(
                            row.get("heuristic_default_has_conservative_source", False)
                        )
                        if not heuristic_default_has_conservative_source and 0 <= heuristic_index < len(candidates):
                            heuristic_default_has_conservative_source = _candidate_has_conservative_source(
                                candidates[int(heuristic_index)]
                            )
                        heuristic_default_conservative_count += int(heuristic_default_has_conservative_source)
                        if _boolish(row.get("policy_may_load_this_sample", False)) or _boolish(
                            row.get("planner_may_load_this_sample", False)
                        ):
                            hidden_leak_rows += 1
                        if row.get("hidden_target_coordinates_redacted") is False:
                            hidden_leak_rows += 1

                    if "closed_loop_label_training_eligible" in row:
                        if not _boolish(row.get("closed_loop_label_training_eligible")):
                            non_training_eligible_label_rows += 1
                        if _boolish(row.get("diagnostic_hash_gate_disabled", False)):
                            diagnostic_label_rows += 1
            elif suffix == ".json":
                json_files_scanned += 1
                payload = _read_json(path)
                split_hits.update(_split_hits(path, payload))
                for value in _collect_key_values(payload, FEATURE_DIM_KEYS):
                    try:
                        dim = int(value)
                    except (TypeError, ValueError):
                        continue
                    feature_dims.add(dim)
                    if dim in OLD_CANDIDATE_FEATURE_DIMS:
                        old_feature_dims.add(dim)
                for value in _collect_key_values(payload, MANIFEST_KEYS):
                    if value not in (None, ""):
                        manifest_values.add(str(value))
                for value in _collect_key_values(payload, METHOD_KEYS):
                    if value not in (None, ""):
                        methods_present.add(str(value))
                for value in _walk_values(payload):
                    if isinstance(value, dict) and "closed_loop_label_training_eligible" in value:
                        if not _boolish(value.get("closed_loop_label_training_eligible")):
                            non_training_eligible_label_rows += 1
                        if _boolish(value.get("diagnostic_hash_gate_disabled", False)):
                            diagnostic_label_rows += 1
        except Exception as exc:  # noqa: BLE001 - audit should report all bad files.
            errors.append(f"{path}: failed to parse/audit: {exc}")

    if train_only and ("validation" in split_hits or "blind" in split_hits):
        errors.append(
            "training preflight saw validation/blind tokens; train on train256 only unless this is an explicit debug run"
        )
    if old_feature_dims:
        errors.append(f"old candidate feature dimensions present: {sorted(old_feature_dims)}")
    if bad_feature_length_rows:
        errors.append(f"candidate feature length mismatch rows: {bad_feature_length_rows}")
    if hidden_leak_rows:
        errors.append(f"candidate decision rows with policy-loadable or unredacted hidden-target fields: {hidden_leak_rows}")
    if require_candidate_pool_v2 and no_opportunity_rows:
        errors.append(f"candidate pool v2 rows without opportunity candidates: {no_opportunity_rows}")
    if require_candidate_pool_v2 and no_hard_negative_rows:
        errors.append(f"candidate pool v2 rows without hard-negative candidates: {no_hard_negative_rows}")
    if require_fixed_strong_default and non_fixed_default_rows:
        errors.append(f"rows not using fixed_strong_default heuristic default: {non_fixed_default_rows}")
    if int(min_rl_headroom_rows) > 0 and int(rl_headroom_rows) < int(min_rl_headroom_rows):
        errors.append(f"rows with at least one RL headroom candidate below minimum: {rl_headroom_rows} < {min_rl_headroom_rows}")
    heuristic_default_conservative_rate = float(
        heuristic_default_conservative_count / max(1, candidate_decision_rows)
    )
    if float(min_heuristic_default_conservative_rate) > 0.0 and (
        heuristic_default_conservative_rate < float(min_heuristic_default_conservative_rate)
    ):
        errors.append(
            "heuristic default conservative rate below minimum: "
            f"{heuristic_default_conservative_rate:.4f} < {float(min_heuristic_default_conservative_rate):.4f}"
        )
    if require_training_eligible_labels and non_training_eligible_label_rows:
        errors.append(f"closed-loop label rows not training eligible: {non_training_eligible_label_rows}")
    if require_training_eligible_labels and diagnostic_label_rows:
        errors.append(f"diagnostic hash-gate-disabled label rows present: {diagnostic_label_rows}")
    if require_single_manifest_version and len(manifest_values) > 1:
        errors.append(f"multiple manifest/version values present: {sorted(manifest_values)}")
    missing_methods = sorted(required_methods.difference(methods_present))
    if missing_methods:
        errors.append(f"required methods not found in artifacts: {missing_methods}")
    if candidate_decision_rows and int(expected_candidate_feature_dim) not in feature_dims:
        warnings.append(f"candidate decision rows found, but expected feature dim {expected_candidate_feature_dim} was not observed")
    if not files:
        errors.append("no JSON/JSONL files found under the supplied paths")

    checks = {
        "no_parse_errors": not any("failed to parse/audit" in error for error in errors),
        "expected_candidate_feature_dim_only": not old_feature_dims
        and not any("candidate_feature_dim=" in error for error in errors),
        "candidate_feature_lengths_ok": bad_feature_length_rows == 0,
        "hidden_target_redaction_ok": hidden_leak_rows == 0,
        "train_only_split_ok": not (train_only and ("validation" in split_hits or "blind" in split_hits)),
        "candidate_pool_v2_ok": not require_candidate_pool_v2 or (no_opportunity_rows == 0 and no_hard_negative_rows == 0),
        "fixed_strong_default_ok": not require_fixed_strong_default or non_fixed_default_rows == 0,
        "rl_headroom_rows_ge_min": int(rl_headroom_rows) >= int(min_rl_headroom_rows),
        "heuristic_default_conservative_rate_ge_min": (
            heuristic_default_conservative_rate >= float(min_heuristic_default_conservative_rate)
        ),
        "closed_loop_labels_training_eligible_ok": not require_training_eligible_labels
        or (non_training_eligible_label_rows == 0 and diagnostic_label_rows == 0),
        "single_manifest_version_ok": not require_single_manifest_version or len(manifest_values) <= 1,
        "required_methods_present_ok": not missing_methods,
    }
    return {
        "schema": "md_qd_swarm_t32_experiment_integrity_audit_v1",
        "passed": not errors and all(checks.values()),
        "files_scanned": len(files),
        "json_files_scanned": int(json_files_scanned),
        "jsonl_files_scanned": int(jsonl_files_scanned),
        "candidate_decision_rows_scanned": int(candidate_decision_rows),
        "candidate_pool_v2_rows_detected": int(candidate_pool_v2_rows),
        "feature_dims_seen": sorted(int(value) for value in feature_dims),
        "old_feature_dims_seen": sorted(int(value) for value in old_feature_dims),
        "split_hits": sorted(split_hits),
        "manifest_values": sorted(manifest_values),
        "methods_present": sorted(methods_present),
        "diagnostic_label_rows": int(diagnostic_label_rows),
        "non_training_eligible_label_rows": int(non_training_eligible_label_rows),
        "non_fixed_default_rows": int(non_fixed_default_rows),
        "no_opportunity_rows": int(no_opportunity_rows),
        "no_hard_negative_rows": int(no_hard_negative_rows),
        "rl_headroom_rows": int(rl_headroom_rows),
        "heuristic_default_conservative_count": int(heuristic_default_conservative_count),
        "heuristic_default_conservative_rate": heuristic_default_conservative_rate,
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "claim_boundary": [
            "This audit checks artifact integrity and split/version drift only.",
            "Passing it does not prove RL success, QD closure, or baseline dominance.",
            "Failing it blocks formal claims until the artifact contract is repaired or the run is downgraded to diagnostic.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="Artifact files or directories to audit.")
    parser.add_argument("--output", default="")
    parser.add_argument("--expected-candidate-feature-dim", type=int, default=106)
    parser.add_argument("--max-jsonl-rows", type=int, default=20000)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--require-candidate-pool-v2", action="store_true")
    parser.add_argument("--require-fixed-strong-default", action="store_true")
    parser.add_argument("--require-training-eligible-labels", action="store_true")
    parser.add_argument("--require-single-manifest-version", action="store_true")
    parser.add_argument("--required-method", action="append", default=[])
    parser.add_argument("--min-rl-headroom-rows", type=int, default=0)
    parser.add_argument("--min-heuristic-default-conservative-rate", type=float, default=0.0)
    args = parser.parse_args()

    report = audit(
        [_resolve(value) for value in args.paths],
        expected_candidate_feature_dim=int(args.expected_candidate_feature_dim),
        max_jsonl_rows=int(args.max_jsonl_rows),
        train_only=bool(args.train_only),
        require_candidate_pool_v2=bool(args.require_candidate_pool_v2),
        require_fixed_strong_default=bool(args.require_fixed_strong_default),
        require_training_eligible_labels=bool(args.require_training_eligible_labels),
        require_single_manifest_version=bool(args.require_single_manifest_version),
        required_methods={str(value) for value in args.required_method},
        min_rl_headroom_rows=int(args.min_rl_headroom_rows),
        min_heuristic_default_conservative_rate=float(args.min_heuristic_default_conservative_rate),
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    if str(args.output).strip():
        output = _resolve(str(args.output))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if bool(report["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
