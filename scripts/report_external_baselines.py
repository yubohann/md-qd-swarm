from __future__ import annotations

import argparse
from pathlib import Path

from aerocity_method.contracts.io import read_json_object


def main() -> int:
    parser = argparse.ArgumentParser(description="Print a concise external deployment table")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    report = read_json_object(args.report)
    print("baseline\tsource\tbuild\tsmoke\tadmission\tdeployment\tmatrix\treuse\tintegrity")
    for row in report["entries"]:
        declared = row["declared"]
        print(
            "\t".join(
                (
                    row["baseline_id"],
                    declared["source_status"],
                    declared["build_status"],
                    declared["smoke_status"],
                    declared["admission_status"],
                    row["deployment_status"],
                    str(row["matrix_eligible"]).lower(),
                    str(row["core_reuse_allowed"]).lower(),
                    row["integrity_status"],
                )
            )
        )
    return 0 if report.get("status") == "PASS" else 8


if __name__ == "__main__":
    raise SystemExit(main())
