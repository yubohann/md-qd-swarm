"""Extract full text from local related-paper PDFs.

The user asked for a serious full-library audit.  This script creates a
traceable extraction cache: every PDF is hashed, duplicates are grouped, and
one canonical full-text file is written per unique PDF.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = Path(r"C:\Users\Administrator\IsaacLab\相关论文")
OUT_DIR = ROOT / "paper_notes" / "related_papers_fulltext_2026-06-23"


def _slug(name: str, limit: int = 96) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", stem, flags=re.UNICODE)
    stem = re.sub(r"_+", "_", stem).strip("_.")
    return stem[:limit] or "paper"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_with_pymupdf(path: Path) -> tuple[str, int, str | None]:
    try:
        import fitz  # PyMuPDF

        parts: list[str] = []
        with fitz.open(path) as doc:
            page_count = int(doc.page_count)
            for index, page in enumerate(doc, start=1):
                text = page.get_text("text") or ""
                parts.append(f"\n\n===== PAGE {index} =====\n{text}")
        return "".join(parts).strip(), page_count, None
    except Exception as exc:  # pragma: no cover - fallback path
        return "", 0, f"pymupdf_error: {type(exc).__name__}: {exc}"


def _extract_with_pypdf(path: Path) -> tuple[str, int, str | None]:
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        parts: list[str] = []
        for index, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            parts.append(f"\n\n===== PAGE {index} =====\n{text}")
        return "".join(parts).strip(), len(reader.pages), None
    except Exception as exc:  # pragma: no cover
        return "", 0, f"pypdf_error: {type(exc).__name__}: {exc}"


def _extract(path: Path) -> tuple[str, int, list[str]]:
    errors: list[str] = []
    text, pages, error = _extract_with_pymupdf(path)
    if error:
        errors.append(error)
    if len(text) >= 500:
        return text, pages, errors
    fallback, fallback_pages, fallback_error = _extract_with_pypdf(path)
    if fallback_error:
        errors.append(fallback_error)
    if len(fallback) > len(text):
        return fallback, fallback_pages, errors
    return text, pages, errors


def _first_nonempty_lines(text: str, limit: int = 18) -> list[str]:
    lines = []
    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if len(line) >= 4:
            lines.append(line)
        if len(lines) >= limit:
            break
    return lines


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_paths = sorted(PAPER_DIR.glob("*.pdf"), key=lambda p: p.name.lower())
    by_hash: dict[str, list[Path]] = {}
    file_rows: list[dict[str, Any]] = []
    for path in pdf_paths:
        digest = _sha256(path)
        by_hash.setdefault(digest, []).append(path)
        file_rows.append(
            {
                "name": path.name,
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": digest,
            }
        )

    unique_rows: list[dict[str, Any]] = []
    for idx, (digest, paths) in enumerate(sorted(by_hash.items(), key=lambda item: item[1][0].name.lower()), start=1):
        canonical = paths[0]
        text, pages, errors = _extract(canonical)
        slug = _slug(canonical.name)
        text_name = f"{idx:03d}_{slug}.extracted.txt"
        text_path = OUT_DIR / text_name
        header = [
            f"canonical_file: {canonical.name}",
            f"sha256: {digest}",
            f"duplicate_count: {len(paths)}",
            "duplicates:",
            *[f"  - {path.name}" for path in paths],
            "",
            "FULL_TEXT:",
            "",
        ]
        text_path.write_text("\n".join(header) + text, encoding="utf-8", errors="replace")
        unique_rows.append(
            {
                "id": idx,
                "canonical_name": canonical.name,
                "canonical_path": str(canonical),
                "sha256": digest,
                "duplicate_count": len(paths),
                "duplicates": [path.name for path in paths],
                "pages": pages,
                "text_chars": len(text),
                "text_words_rough": len(re.findall(r"\w+", text)),
                "extracted_text": str(text_path.relative_to(ROOT)),
                "extraction_errors": errors,
                "first_lines": _first_nonempty_lines(text),
                "needs_ocr_or_manual_check": bool(len(text) < max(1000, pages * 200)),
            }
        )

    manifest = {
        "schema": "md_qd_swarm_related_paper_fulltext_manifest_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "paper_dir": str(PAPER_DIR),
        "pdf_count": len(pdf_paths),
        "unique_pdf_count": len(unique_rows),
        "duplicate_group_count": sum(1 for paths in by_hash.values() if len(paths) > 1),
        "output_dir": str(OUT_DIR.relative_to(ROOT)),
        "files": file_rows,
        "unique_papers": unique_rows,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "pdf_count": len(pdf_paths),
                "unique_pdf_count": len(unique_rows),
                "duplicate_group_count": manifest["duplicate_group_count"],
                "output_dir": str(OUT_DIR.relative_to(ROOT)),
                "low_text_or_ocr_candidates": sum(1 for row in unique_rows if row["needs_ocr_or_manual_check"]),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
