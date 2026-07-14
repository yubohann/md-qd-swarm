"""Audit the official MARVEL dataset/interface contract.

This script is deliberately small and mechanical. It records what the official
MARVEL checkout can actually provide: test files, maps_test size, checkpoint,
native TestWorker metrics, and SAC-style model/training signals. The output is
used as a dataset-adaptation guard before any A/B/C training claim.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260625_official_interface_audit")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _constant_assignments(path: Path, names: set[str]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    try:
        tree = ast.parse(_read(path), filename=str(path))
    except SyntaxError:
        return values
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        try:
            value = ast.literal_eval(node.value)
        except Exception:
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in names:
                values[target.id] = value
    return values


def _perf_metric_keys(test_worker_text: str) -> list[str]:
    keys = set(re.findall(r"self\.perf_metrics\[['\"]([^'\"]+)['\"]\]", test_worker_text))
    return sorted(keys)


def _printed_driver_metrics(test_driver_text: str) -> list[str]:
    printed = []
    for line in test_driver_text.splitlines():
        if "print(" in line and ("Average" in line or "Std" in line or "Max" in line or "Min" in line):
            printed.append(line.strip())
    return printed


def _model_signals(driver_text: str, model_text: str) -> dict[str, bool]:
    probes = {
        "policy_net": "PolicyNet" in driver_text and "class PolicyNet" in model_text,
        "twin_q_net": "global_q_net1" in driver_text and "global_q_net2" in driver_text,
        "target_q_net": "global_target_q_net1" in driver_text and "global_target_q_net2" in driver_text,
        "entropy_temperature": "log_alpha" in driver_text,
        "replay_buffer": (
            "replay_buffer" in driver_text
            or "experience_buffer" in driver_text
            or "episode_buffer" in driver_text
            or "Replay" in driver_text
        ),
        "frontier_distribution": "frontier_distribution" in model_text,
        "heading_features": "neighbor_best_headings" in model_text and "headings_visited" in model_text,
        "action_pruning_mask": "edge_padding_mask" in model_text,
        "graph_attention": "MultiHeadAttention" in model_text and "SingleHeadAttention" in model_text,
    }
    return probes


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# MARVEL Official Interface Audit",
        "",
        f"OK: `{report['ok']}`",
        f"MARVEL root: `{report['marvel_root']}`",
        f"maps_test count: `{report['maps_test_count']}`",
        f"checkpoint: `{report['checkpoint_path']}`",
        f"checkpoint exists: `{report['checkpoint_exists']}`",
        f"checkpoint bytes: `{report['checkpoint_bytes']}`",
        "",
        "## Native TestWorker Metrics",
        "",
    ]
    for key in report["native_perf_metric_keys"]:
        lines.append(f"- `{key}`")
    lines.extend(
        [
            "",
            "## Metric Boundary",
            "",
            f"- Official native metrics include collision: `{report['metric_boundary']['collision_native']}`",
            f"- Official native metrics include communication: `{report['metric_boundary']['communication_native']}`",
            "- If collision/communication are reported later, they must be marked as adapter/proxy metrics unless explicitly instrumented in official env state.",
            "",
            "## Official Parameter Snapshot",
            "",
        ]
    )
    for key, value in sorted(report["official_parameters"].items()):
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## SAC / Graph Policy Signals", ""])
    for key, value in sorted(report["model_signals"].items()):
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Dataset-Adaptation Decision", ""])
    lines.extend(report["dataset_adaptation_decision"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    marvel_root = Path(args.marvel_root)
    if not marvel_root.is_absolute():
        marvel_root = root / marvel_root
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    test_driver = marvel_root / "test_driver.py"
    test_parameter = marvel_root / "test_parameter.py"
    train_parameter = marvel_root / "parameter.py"
    test_worker = marvel_root / "utils" / "test_worker.py"
    model = marvel_root / "utils" / "model.py"
    maps_test = marvel_root / "maps_test"
    checkpoint = marvel_root / "load_model" / "MARVEL" / "checkpoint.pth"

    required_files = [test_driver, test_parameter, train_parameter, test_worker, model]
    missing = [str(path) for path in required_files if not path.is_file()]
    test_worker_text = _read(test_worker) if test_worker.is_file() else ""
    test_driver_text = _read(test_driver) if test_driver.is_file() else ""
    driver_text = _read(marvel_root / "driver.py") if (marvel_root / "driver.py").is_file() else ""
    model_text = _read(model) if model.is_file() else ""
    parameter_names = {
        "N_AGENTS",
        "FOV",
        "V_FOV",
        "NUM_HEADING_CANDIDATES",
        "NUM_ANGLES_BIN",
        "REPLAY_SIZE",
        "BATCH_SIZE",
        "LR",
        "TRAIN_ALGO",
        "MAX_EPISODE_STEP",
        "NUM_SIM_STEPS",
        "SENSOR_RANGE",
        "UTILITY_RANGE",
    }
    official_parameters = {}
    official_parameters.update(_constant_assignments(train_parameter, parameter_names))
    official_parameters.update({f"test_{k}": v for k, v in _constant_assignments(test_parameter, parameter_names).items()})
    native_metric_keys = _perf_metric_keys(test_worker_text)
    maps = sorted(maps_test.glob("*.png")) if maps_test.is_dir() else []
    metric_key_blob = " ".join(native_metric_keys).lower()
    report: dict[str, Any] = {
        "schema": "md_qd_swarm_marvel_official_interface_audit_v1",
        "ok": not missing and maps_test.is_dir() and checkpoint.is_file(),
        "marvel_root": str(marvel_root),
        "missing_required_files": missing,
        "maps_test_count": len(maps),
        "maps_test_examples": [path.name for path in maps[:10]],
        "checkpoint_path": str(checkpoint),
        "checkpoint_exists": checkpoint.is_file(),
        "checkpoint_bytes": checkpoint.stat().st_size if checkpoint.is_file() else 0,
        "native_perf_metric_keys": native_metric_keys,
        "driver_printed_metric_lines": _printed_driver_metrics(test_driver_text),
        "official_parameters": official_parameters,
        "model_signals": _model_signals(driver_text, model_text),
        "metric_boundary": {
            "collision_native": "collision" in metric_key_blob,
            "communication_native": "comm" in metric_key_blob or "communication" in metric_key_blob,
            "overlap_native": "overlap_ratio_history" in native_metric_keys,
            "makespan_native_or_derivable": "length_history" in native_metric_keys,
        },
        "dataset_adaptation_decision": [
            "- Treat `maps_test` and `TestWorker` as the official MARVEL validation backend.",
            "- A/B/C executors must consume the official graph/frontier/heading/action-mask observation contract before any official benchmark claim.",
            "- Local `marvel_adapter.py` remains a proxy/local-QD evaluator and cannot be used as the official MARVEL main-table backend.",
            "- Native official metrics are explored rate, success, travel distance, length/makespan history, and overlap history.",
            "- Collision and communication require explicit additional instrumentation or must be labeled as proxy metrics.",
        ],
    }

    json_path = output_dir / "marvel_official_interface_audit.json"
    md_path = output_dir / "marvel_official_interface_audit.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_markdown(md_path, report)
    print(json.dumps({"json": str(json_path), "md": str(md_path), "ok": report["ok"]}, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
