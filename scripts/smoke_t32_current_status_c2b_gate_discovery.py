"""CPU-only regression smoke for current-status C2b gate discovery."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import update_t32_current_status as status


CONTRACT_HASH = "a" * 64


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def manifest_payload(mode: str) -> dict[str, object]:
    return {
        "schema": "md_qd_swarm_t32_c2b_slate_job_manifest_v2",
        "study_mode": mode,
    }


def gate_payload(
    *,
    mode: str,
    manifest: Path,
    summary: Path,
    schema: str,
) -> dict[str, object]:
    return {
        "schema": schema,
        "mode": mode,
        "machine_contract_sha256": CONTRACT_HASH,
        "job_manifest": str(manifest),
        "job_manifest_sha256": status._sha256(manifest),
        "summary": str(summary),
        "summary_sha256": status._sha256(summary),
        "gate_status": "fail_c2b_slate_oracle",
        "unlocks": None,
        "retrain_permission": False,
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="t32_c2b_status_gate_") as raw:
        root = Path(raw)
        notes = root / "paper_notes"
        micro_manifest = root / "micro_manifest.json"
        micro_summary = root / "micro_summary.json"
        write_json(micro_manifest, manifest_payload("micro"))
        write_json(micro_summary, {"schema": "synthetic_summary"})
        micro_gate = notes / "micro" / "c2b_micro_gate.json"
        write_json(
            micro_gate,
            gate_payload(
                mode="micro",
                manifest=micro_manifest,
                summary=micro_summary,
                schema="md_qd_swarm_t32_c2b_slate_oracle_gate_v2",
            ),
        )

        discovered, diagnostics = status._discover_current_c2b_gates(
            CONTRACT_HASH, notes_root=notes
        )
        assert not diagnostics
        assert discovered["micro"][0] == micro_gate

        # A gate that names micro but binds a confirmatory source must not become authority.
        write_json(micro_manifest, manifest_payload("confirmatory"))
        write_json(
            micro_gate,
            gate_payload(
                mode="micro",
                manifest=micro_manifest,
                summary=micro_summary,
                schema="md_qd_swarm_t32_c2b_slate_oracle_gate_v2",
            ),
        )
        discovered, diagnostics = status._discover_current_c2b_gates(
            CONTRACT_HASH, notes_root=notes
        )
        assert "micro" not in discovered
        assert any("mismatched source JobManifest" in item for item in diagnostics)

        # Restore the correct source, then verify duplicate current micro gates fail closed.
        write_json(micro_manifest, manifest_payload("micro"))
        write_json(
            micro_gate,
            gate_payload(
                mode="micro",
                manifest=micro_manifest,
                summary=micro_summary,
                schema="md_qd_swarm_t32_c2b_slate_oracle_gate_v2",
            ),
        )
        legacy_gate = notes / "legacy" / "c2b_slate_oracle_gate.json"
        write_json(
            legacy_gate,
            gate_payload(
                mode="micro",
                manifest=micro_manifest,
                summary=micro_summary,
                schema="md_qd_swarm_t32_c2b_slate_oracle_gate_v1",
            ),
        )
        discovered, diagnostics = status._discover_current_c2b_gates(
            CONTRACT_HASH, notes_root=notes
        )
        assert "micro" not in discovered
        assert any("ambiguous current-contract C2b micro gates" in item for item in diagnostics)

    print(
        json.dumps(
            {
                "status": "pass",
                "v2_micro_filename_discovered": True,
                "source_mode_mismatch_rejected": True,
                "duplicate_micro_gate_rejected": True,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
