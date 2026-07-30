"""Collect immutable evidence from a completed FALCON build container."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any


def _run(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(args),
        check=check,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clean_wsl_noise(value: str) -> str:
    return value.replace("\x00", "").strip()


def _windows_path_from_docker_source(source: str) -> Path:
    match = re.fullmatch(r"/mnt/([a-zA-Z])/(.*)", source)
    if match is None:
        return Path(source)
    drive, remainder = match.groups()
    return Path(f"{drive.upper()}:/{remainder}")


def _workspace_source(inspect_row: dict[str, Any]) -> Path:
    for mount in inspect_row.get("Mounts", ()):
        if mount.get("Destination") == "/workspace" and mount.get("Type") == "bind":
            return _windows_path_from_docker_source(str(mount["Source"]))
    raise ValueError("FALCON build container has no bind-mounted /workspace")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--container", required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--compatibility-patch",
        type=Path,
        default=Path("configs/external/falcon_container/rtx4090-sm89.patch"),
    )
    args = parser.parse_args()

    root = args.root.resolve()
    output = root / "reports" / "benchmark-qualification" / "falcon" / args.case_id
    output.mkdir(parents=True, exist_ok=True)

    inspect_result = _run("wsl.exe", "-e", "docker", "inspect", args.container)
    inspect_payload: list[dict[str, Any]] = json.loads(inspect_result.stdout)
    if len(inspect_payload) != 1:
        raise ValueError("expected exactly one FALCON build container")
    inspect_row = inspect_payload[0]
    (output / "container-inspect.json").write_text(
        json.dumps(inspect_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    logs_result = _run("wsl.exe", "-e", "docker", "logs", args.container, check=False)
    log_text = "\n".join(
        part for part in (logs_result.stdout.rstrip(), logs_result.stderr.rstrip()) if part
    )
    (output / "build.log").write_text(log_text + "\n", encoding="utf-8")

    source = root / "external" / "baselines" / "falcon-official"
    workspace = _workspace_source(inspect_row).resolve()
    build_copy = workspace / "src" / "FALCON"
    patch = (
        args.compatibility_patch
        if args.compatibility_patch.is_absolute()
        else root / args.compatibility_patch
    ).resolve()
    if not build_copy.is_dir():
        raise FileNotFoundError(f"missing FALCON build copy: {build_copy}")
    if not patch.is_file():
        raise FileNotFoundError(f"missing compatibility patch: {patch}")
    source_commit = _run("git", "-C", str(source), "rev-parse", "HEAD").stdout.strip()
    build_commit = _run("git", "-C", str(build_copy), "rev-parse", "HEAD").stdout.strip()
    build_diff = _run("git", "-C", str(build_copy), "diff", "--no-ext-diff").stdout
    (output / "compatibility.diff").write_text(build_diff, encoding="utf-8")

    state = inspect_row["State"]
    summary = {
        "schema_version": "falcon-build-qualification-v1",
        "case_id": args.case_id,
        "container": args.container,
        "container_id": inspect_row["Id"],
        "image": inspect_row["Config"]["Image"],
        "image_id": inspect_row["Image"],
        "exit_code": int(state["ExitCode"]),
        "oom_killed": bool(state["OOMKilled"]),
        "source_commit": source_commit,
        "build_copy_commit": build_commit,
        "source_locked": source_commit == build_commit,
        "build_workspace": str(workspace.relative_to(root)).replace("\\", "/"),
        "compatibility_patch": str(patch.relative_to(root)).replace("\\", "/"),
        "compatibility_patch_sha256": _sha256(patch),
        "compatibility_diff_sha256": hashlib.sha256(build_diff.encode()).hexdigest(),
        "build_log_sha256": _sha256(output / "build.log"),
        "observed_tf_conversions_failure": "tf_conversions/tf_eigen.h" in log_text,
        "status": "PASS" if int(state["ExitCode"]) == 0 and not state["OOMKilled"] else "FAIL",
        "stderr_note": _clean_wsl_noise(inspect_result.stderr),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["status"] == "PASS" else 8


if __name__ == "__main__":
    raise SystemExit(main())
