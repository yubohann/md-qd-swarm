"""CPU-only strict-schema smoke for E8g evaluator-only hidden target manifests."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.e8g_active_helpers import normalize_evaluator_hidden_targets


TARGET_ROOT = ROOT / "paper_notes" / "t32_plan19_c3_development_collection_20260712" / "targets" / "L0" / "seed2026079400" / "L0"
DEFAULT_OUTPUT = ROOT / "paper_notes" / "t32_plan19_c3_development_collection_20260712" / "e8g_hidden_target_manifest_schema_smoke_v1.json"
NORMALIZER_MODULE = ROOT / "method" / "t32_qd_rl" / "e8g_active_helpers.py"
SCHEMA = "md_qd_swarm_t32_e8g_hidden_target_manifest_schema_smoke_v1"


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        temporary = Path(handle.name)
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _points(public: dict[str, Any], hidden: dict[str, Any]) -> list[tuple[float, float, float]]:
    return normalize_evaluator_hidden_targets(
        hidden,
        expected_target_ids=[str(value) for value in list(public.get("target_ids") or [])],
        expected_layout_id=str(public.get("layout_id") or ""),
        expected_geometry_owner=str(public.get("geometry_owner") or ""),
    )


def _expect_rejected(public: dict[str, Any], hidden: dict[str, Any], expected: str) -> str:
    try:
        _points(public, hidden)
    except ValueError as exc:
        message = str(exc)
        if expected not in message:
            raise AssertionError(f"expected {expected!r}, got {message!r}") from exc
        return message
    raise AssertionError(f"expected fail-closed hidden-manifest rejection containing {expected!r}")


def run(output: Path, root: Path = TARGET_ROOT) -> dict[str, Any]:
    positive: dict[str, bool] = {}
    negative: dict[str, str] = {}
    source_hashes: dict[str, str] = {}
    for owner in ("g0", "g1"):
        public_path = root / f"L0_seed2026079400_{owner}_public_manifest.json"
        hidden_path = root / f"L0_seed2026079400_{owner}_hidden_manifest.json"
        public, hidden = _read(public_path), _read(hidden_path)
        points = _points(public, hidden)
        positive[f"{owner}_active_schema_normalizes"] = len(points) == int(public["target_count"]) == 32
        positive[f"{owner}_target_id_order_bound"] = tuple(str(row["target_id"]) for row in hidden["targets"]) == tuple(public["target_ids"])
        source_hashes[f"{owner}_public"] = _sha(public_path)
        source_hashes[f"{owner}_hidden"] = _sha(hidden_path)
        if owner == "g0":
            malformed = copy.deepcopy(hidden)
            malformed["targets"][0] = list(malformed["targets"][0]["xyz_m"])
            negative["legacy_raw_xyz_rejected"] = _expect_rejected(public, malformed, "exactly target_id and xyz_m")
            malformed = copy.deepcopy(hidden)
            malformed["targets"][0]["unexpected"] = "x"
            negative["unexpected_target_field_rejected"] = _expect_rejected(public, malformed, "exactly target_id and xyz_m")
            malformed = copy.deepcopy(hidden)
            malformed["targets"][0]["xyz_m"][1] = float("inf")
            negative["nonfinite_coordinate_rejected"] = _expect_rejected(public, malformed, "finite numeric")
            malformed = copy.deepcopy(hidden)
            malformed["policy_loadable"] = True
            negative["policy_loadable_hidden_manifest_rejected"] = _expect_rejected(public, malformed, "policy_loadable=false")
            malformed = copy.deepcopy(hidden)
            malformed["targets"][0]["target_id"] = "wrong-target-id"
            negative["public_hidden_target_binding_rejected"] = _expect_rejected(public, malformed, "exactly match public target_ids in order")
    passed = all(positive.values()) and len(negative) == 5
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass_e8g_hidden_target_manifest_schema" if passed else "fail_e8g_hidden_target_manifest_schema",
        "passed": passed,
        "isaac_started": False,
        "positive_checks": positive,
        "negative_checks": negative,
        "source_hashes": {"normalizer_module": _sha(NORMALIZER_MODULE), **source_hashes},
        "claim_boundary": "CPU-only evaluator-manifest schema and public/hidden target binding check; no Isaac rollout or scientific result was produced.",
    }
    _write(output.resolve(), payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--target-root", type=Path, default=TARGET_ROOT)
    args = parser.parse_args()
    result = run(args.output, args.target_root.resolve())
    print(json.dumps({"gate_status": result["gate_status"], "output": str(args.output.resolve())}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
