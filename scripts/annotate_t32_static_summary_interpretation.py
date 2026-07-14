"""Bind a historical static summary to the current interpretation contract.

This is a provenance-only migration.  It preserves the artifact-generation
contract hash and all experimental outcomes, then records the current contract
used to interpret the old artifact.  It does not rerun generation, change a
gate, or unlock any experimental stage.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.experiment_protocol import (  # noqa: E402
    DEFAULT_CONTRACT_PATH,
    load_t32_machine_contract,
)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _is_sha256(value: object) -> bool:
    text = str(value or "").lower()
    return len(text) == 64 and all(char in "0123456789abcdef" for char in text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        help="Summary JSON. Defaults to machine-contract artifacts.latest_profile_static_summary.",
    )
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    contract = load_t32_machine_contract(DEFAULT_CONTRACT_PATH)
    if args.summary:
        summary_path = Path(args.summary)
        if not summary_path.is_absolute():
            summary_path = ROOT / summary_path
    else:
        summary_path = ROOT / str(
            (contract.get("artifacts") or {})["latest_profile_static_summary"]
        )
    summary = _read_json(summary_path)

    artifact_hash = summary.get("artifact_contract_sha256") or summary.get(
        "machine_contract_sha256"
    )
    if not _is_sha256(artifact_hash):
        raise ValueError(
            "Historical summary has no valid artifact-generation contract SHA256; "
            "refusing to invent provenance."
        )
    artifact_hash = str(artifact_hash).lower()
    current_hash = str(contract["_contract_sha256"]).lower()

    expected = {
        "machine_contract_sha256": artifact_hash,
        "artifact_contract_sha256": artifact_hash,
        "interpretation_contract_sha256": current_hash,
        "interpretation_contract_version": str(contract.get("contract_version")),
        "artifact_contract_differs_from_current": artifact_hash != current_hash,
        "contract_binding_semantics": (
            "machine_contract_sha256/artifact_contract_sha256 identify the artifact-generation "
            "contract; interpretation_contract_* identify the current contract used to interpret "
            "the artifact. Reinterpretation may add metadata but must not rewrite generation provenance."
        ),
    }
    changed = any(summary.get(key) != value for key, value in expected.items())
    if not args.check_only and changed:
        summary.update(expected)
        summary["interpretation_annotation_utc"] = datetime.now(timezone.utc).isoformat()
        summary["interpretation_annotation_kind"] = "provenance_only_no_outcome_change"
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print(
        json.dumps(
            {
                "summary": str(summary_path),
                "artifact_contract_sha256": artifact_hash,
                "interpretation_contract_sha256": current_hash,
                "artifact_contract_differs_from_current": artifact_hash != current_hash,
                "changed": changed,
                "check_only": bool(args.check_only),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
