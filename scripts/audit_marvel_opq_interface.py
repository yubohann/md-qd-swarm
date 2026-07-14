"""Audit MARVEL O/P/Q-lite neural interfaces without running experiments."""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import sys
from pathlib import Path
from typing import Any

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - exercised on minimal audit hosts
    torch = None  # type: ignore[assignment]


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _add_project_path() -> None:
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_interface_audit")
    parser.add_argument("--strict", action="store_true")
    return parser


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _constant_assignments(path: Path, names: set[str]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    if not path.is_file():
        return values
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


def _official_contract(marvel_root: Path) -> dict[str, Any]:
    model_path = marvel_root / "utils" / "model.py"
    parameter_path = marvel_root / "parameter.py"
    checkpoint_path = marvel_root / "load_model" / "MARVEL" / "checkpoint.pth"
    maps_test = marvel_root / "maps_test"
    model_text = _read(model_path) if model_path.is_file() else ""
    params = _constant_assignments(
        parameter_path,
        {"NODE_DIM", "EMBEDDING_DIM", "NUM_ANGLES_BIN", "NUM_HEADING_CANDIDATES", "N_AGENTS", "TRAIN_ALGO"},
    )
    signals = {
        "model_py_exists": model_path.is_file(),
        "policy_net": "class PolicyNet" in model_text,
        "q_net": "class QNet" in model_text,
        "encode_graph": "def encode_graph" in model_text,
        "frontier_conv1d": "frontiers_embedding" in model_text and "Conv1d" in model_text,
        "heading_embeddings": "best_headings_embedding" in model_text and "visited_headings_embedding" in model_text,
        "pointer": "SingleHeadAttention" in model_text and "self.pointer" in model_text,
        "action_mask": "edge_padding_mask" in model_text and "masked_fill" in model_text,
        "checkpoint_exists": checkpoint_path.is_file(),
        "maps_test_exists": maps_test.is_dir(),
        "maps_test_count_100": len(list(maps_test.glob("*.png"))) >= 100 if maps_test.is_dir() else False,
    }
    return {"signals": signals, "parameters": params, "ok": all(signals.values())}


def _class_contract() -> dict[str, Any]:
    root = project_root()
    required = {
        "O": {
            "method.marvel_o_lite_pointer_adapter": [
                "DescriptorTokenEncoder",
                "CandidateDescriptorGrounding",
                "MarvelOLitePointerAdapter",
            ]
        },
        "P": {
            "method.marvel_p_lite_sequence_recovery": [
                "MarvelPLiteSequenceRecovery",
            ]
        },
        "Q": {
            "method.marvel_q_lite_role_adapter": [
                "DescEncoder",
                "GlobalGraphSummaryPool",
                "AgentStateEncoder",
                "RolePrototypeAllocator",
                "AgentRoleAttention",
                "RoleConditionedActionAdapter",
                "MarvelQLiteRoleAdapter",
            ]
        },
    }
    contract: dict[str, Any] = {}
    for route, modules in required.items():
        route_rows = {}
        for module_name, class_names in modules.items():
            try:
                module = __import__(module_name, fromlist=class_names)
            except Exception as exc:
                source_path = root / (module_name.replace(".", "/") + ".py")
                source = _read(source_path) if source_path.is_file() else ""
                class_rows = {
                    class_name: {
                        "exists": f"class {class_name}" in source,
                        "module": module_name,
                        "source_fallback": True,
                    }
                    for class_name in class_names
                }
                route_rows[module_name] = {
                    "ok": all(row["exists"] for row in class_rows.values()),
                    "import_error": str(exc),
                    "classes": class_rows,
                }
                continue
            class_rows = {}
            for class_name in class_names:
                obj = getattr(module, class_name, None)
                class_rows[class_name] = {
                    "exists": inspect.isclass(obj),
                    "module": getattr(obj, "__module__", "") if obj is not None else "",
                }
            route_rows[module_name] = {
                "ok": all(row["exists"] for row in class_rows.values()),
                "classes": class_rows,
            }
        contract[route] = route_rows
    ok = all(module_row["ok"] for route in contract.values() for module_row in route.values())
    return {"ok": ok, "routes": contract}


def _run_lite_smokes() -> dict[str, Any]:
    if torch is None:
        return {
            "O_lite": {"ok": False, "reason": "torch_unavailable", "mask_violation_count": None},
            "P_lite": {"ok": False, "reason": "torch_unavailable", "mask_violation_count": None},
            "Q_lite": {"ok": False, "reason": "torch_unavailable", "mask_violation_count": None},
        }

    from method.marvel_o_lite_pointer_adapter import MarvelOLitePointerAdapter, smoke_inputs as o_inputs
    from method.marvel_p_lite_sequence_recovery import MarvelPLiteSequenceRecovery, smoke_inputs as p_inputs
    from method.marvel_q_lite_role_adapter import MarvelQLiteRoleAdapter, smoke_inputs as q_inputs

    torch.manual_seed(20260626)
    o_payload = o_inputs()
    o_model = MarvelOLitePointerAdapter(embedding_dim=128, candidate_feature_dim=9)
    o_out = o_model(**o_payload)
    o_probe = o_model.make_probe_copy()
    o_nonzero = dict(o_payload)
    o_nonzero["desc_prime"] = torch.ones_like(o_nonzero["desc_prime"]) * 0.25
    o_probe_out = o_probe(**o_nonzero)
    o_changed = float((o_out.logp.argmax(dim=-1) != o_probe_out.logp.argmax(dim=-1)).float().mean().item())

    p_payload = p_inputs(action_count=12)
    p_model = MarvelPLiteSequenceRecovery(action_count=12, horizon=4, candidate_feature_dim=9)
    p_out = p_model(**p_payload)

    q_payload = q_inputs(action_count=12, node_dim=7, frontier_dim=8, agent_state_dim=6)
    q_model = MarvelQLiteRoleAdapter(node_dim=7, frontier_dim=8, agent_state_dim=6, action_count=12)
    q_out = q_model(**q_payload)
    q_probe = q_model.make_probe_copy()
    q_nonzero = dict(q_payload)
    q_nonzero["desc_prime"] = torch.ones_like(q_nonzero["desc_prime"]) * 0.25
    q_probe_out = q_probe(**q_nonzero)
    q_role_weight_l1 = float((q_out.role_weights - q_probe_out.role_weights).abs().mean().detach().cpu().item())

    return {
        "O_lite": {
            "zero_adapter_delta_norm": o_out.query_delta_norm + o_out.candidate_delta_norm,
            "mask_violation_count": o_out.mask_violation_count,
            "probe_changed_rate": o_changed,
            "ok": o_out.mask_violation_count == 0 and o_out.query_delta_norm <= 1e-8 and o_out.candidate_delta_norm <= 1e-8,
        },
        "P_lite": {
            "logp_shape": list(p_out.logp.shape),
            "mask_violation_count": p_out.mask_violation_count,
            "action_diff_rate_vs_official": p_out.action_diff_rate_vs_official,
            "ok": p_out.mask_violation_count == 0,
        },
        "Q_lite": {
            "logp_shape": list(q_out.logp.shape),
            "role_weights_shape": list(q_out.role_weights.shape),
            "role_entropy": q_out.role_entropy,
            "probe_role_weight_l1": q_role_weight_l1,
            "role_delta_norm": q_out.role_delta_norm,
            "mask_violation_count": q_out.mask_violation_count,
            "ok": q_out.mask_violation_count == 0 and q_out.role_delta_norm <= 1e-8,
        },
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# MARVEL OPQ Interface Audit",
        "",
        f"OK: `{report['ok']}`",
        f"experiments started: `{report['experiments_started']}`",
        "",
        "## Official Contract",
        "",
    ]
    for key, value in report["official_contract"]["signals"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Lite Interfaces", ""])
    for route, payload in report["lite_smokes"].items():
        lines.append(f"- `{route}`: ok=`{payload.get('ok')}`, mask_violation_count=`{payload.get('mask_violation_count')}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    _add_project_path()
    args = build_argparser().parse_args()
    root = project_root()
    marvel_root = Path(args.marvel_root)
    if not marvel_root.is_absolute():
        marvel_root = root / marvel_root
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    official = _official_contract(marvel_root)
    classes = _class_contract()
    smokes = _run_lite_smokes()
    blockers = []
    if torch is None:
        blockers.append("torch_unavailable_for_tensor_forward_smoke")
    if not official["ok"]:
        blockers.append("official_contract_incomplete")
    if not classes["ok"]:
        blockers.append("required_lite_classes_missing")
    report = {
        "schema": "md_qd_swarm_marvel_opq_interface_audit_v1",
        "experiments_started": False,
        "training_started": False,
        "official_rollouts_started": False,
        "torch_available": torch is not None,
        "marvel_root": str(marvel_root),
        "official_contract": official,
        "class_contract": classes,
        "lite_smokes": smokes,
        "blockers": blockers,
        "ok": official["ok"] and classes["ok"] and all(payload["ok"] for payload in smokes.values()),
    }
    json_path = output_dir / "marvel_opq_interface_audit.json"
    md_path = output_dir / "marvel_opq_interface_audit.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_markdown(md_path, report)
    print(json.dumps({"json": str(json_path), "md": str(md_path), "ok": report["ok"]}, indent=2, ensure_ascii=False))
    return 0 if report["ok"] or not args.strict else 1


if __name__ == "__main__":
    raise SystemExit(main())
