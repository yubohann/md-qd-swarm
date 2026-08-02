from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_module(root: Path):
    path = root / "scripts" / "audit_c2_decision_interface.py"
    spec = importlib.util.spec_from_file_location("audit_c2_decision_interface", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pinned_c2_decision_interface_requires_an_isolated_overlay():
    root = Path(__file__).resolve().parents[2]
    module = _load_module(root)
    report = module.audit_c2_decision_interface(root / "external" / "baselines" / "c2-explorer")

    assert report["status"] == "PASS"
    assert report["decision_interface"]["external_selector_endpoint_found"] is False
    assert report["decision_interface"]["periodic_internal_replanning"] is True
    assert report["trajectory_server_boundary"]["requires_strictly_increasing_traj_id"] is True
    assert report["trajectory_server_boundary"]["safe_for_unvalidated_external_bsplines"] is False
    assert report["adapter_verdict"]["status"] == "REQUIRES_ISOLATED_OVERLAY"
