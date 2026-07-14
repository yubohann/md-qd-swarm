"""Audit desktop SWEVO/QD-safety paper and GitHub packages.

This script creates a traceable index over the two user-provided desktop
packages. It is deliberately mechanism-oriented: PDFs are hashed/extracted and
repositories are indexed by key files and relevant safety/QD/MARL terms.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper_notes" / "patch279_swevo_qd_safety_external_audit_2026-06-23"

PACKAGE_ROOTS = [
    Path(r"C:\Users\Administrator\Desktop\SWEVO_QD_Safety_Papers_GitHub"),
    Path(r"C:\Users\Administrator\Desktop\MD_QD_Swarm_QD_Safety_TopVenue_Package_2026-06-23"),
]

REPO_DIRS = [
    Path(r"C:\Users\Administrator\Desktop\SWEVO_QD_Safety_Papers_GitHub\github_repos"),
]

PDF_DIRS = [
    Path(r"C:\Users\Administrator\Desktop\SWEVO_QD_Safety_Papers_GitHub\papers"),
    Path(r"C:\Users\Administrator\Desktop\MD_QD_Swarm_QD_Safety_TopVenue_Package_2026-06-23\papers"),
]

KEYWORD_GROUPS = {
    "qd_archive": [
        "quality-diversity",
        "quality diversity",
        "map-elites",
        "map elites",
        "archive",
        "repertoire",
        "qd-score",
        "qd score",
        "novelty",
        "descriptor",
        "behavior descriptor",
        "emitter",
    ],
    "safety_constraints": [
        "safe",
        "safety",
        "constraint",
        "barrier",
        "control barrier",
        "cbf",
        "collision",
        "avoidance",
        "certificate",
        "shield",
        "feasible",
        "violation",
    ],
    "swarm_multiagent": [
        "swarm",
        "multi-agent",
        "multiagent",
        "multi robot",
        "multi-robot",
        "uav",
        "drone",
        "quadrotor",
        "crazyflie",
        "formation",
        "flocking",
        "neighbor",
    ],
    "graph_role_executor": [
        "graph",
        "gnn",
        "attention",
        "message",
        "communication",
        "role",
        "decentralized",
        "centralized training",
        "critic",
        "policy",
    ],
    "uncertainty_dynamic": [
        "uncertain",
        "uncertainty",
        "noise",
        "dynamic",
        "non-stationary",
        "re-evaluation",
        "robust",
        "domain randomization",
    ],
    "mpe_isaaclab": [
        "mpe",
        "pettingzoo",
        "vmas",
        "isaac",
        "isaaclab",
        "crazyflie",
        "omnidrones",
        "aerial gym",
    ],
}

REPO_KEYWORDS = {
    "qd": ["map_elites", "map-elites", "mapelites", "archive", "repertoire", "emitter", "qd", "quality"],
    "safety": ["gcbf", "cbf", "barrier", "safe", "safety", "constraint", "collision", "certificate"],
    "graph": ["graph", "gnn", "attention", "message", "neighbor", "edge"],
    "marl": ["marl", "multiagent", "multi-agent", "mpe", "actor", "critic", "policy", "ppo"],
    "uncertain": ["uncertain", "uncertainty", "dynamic", "re_eval", "reeval", "noise"],
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _slug(name: str, limit: int = 100) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[^\w\u4e00-\u9fff.+-]+", "_", stem, flags=re.UNICODE)
    stem = re.sub(r"_+", "_", stem).strip("_.")
    return stem[:limit] or "item"


def _extract_pdf_text(path: Path) -> tuple[str, int, list[str]]:
    errors: list[str] = []
    try:
        import fitz

        parts = []
        with fitz.open(path) as doc:
            pages = int(doc.page_count)
            for idx, page in enumerate(doc, start=1):
                parts.append(f"\n\n===== PAGE {idx} =====\n{page.get_text('text') or ''}")
        text = "".join(parts).strip()
        if len(text) >= 500:
            return text, pages, errors
    except Exception as exc:
        errors.append(f"pymupdf: {type(exc).__name__}: {exc}")
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        parts = []
        for idx, page in enumerate(reader.pages, start=1):
            parts.append(f"\n\n===== PAGE {idx} =====\n{page.extract_text() or ''}")
        return "".join(parts).strip(), len(reader.pages), errors
    except Exception as exc:
        errors.append(f"pypdf: {type(exc).__name__}: {exc}")
    return "", 0, errors


def _clean_text(text: str) -> str:
    text = re.sub(r"===== PAGE \d+ =====", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _first_lines(text: str, limit: int = 14) -> list[str]:
    lines: list[str] = []
    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if len(line) >= 5:
            lines.append(line)
        if len(lines) >= limit:
            break
    return lines


def _count_groups(text: str, groups: dict[str, list[str]]) -> dict[str, int]:
    lower = text.lower()
    return {group: sum(lower.count(token) for token in tokens) for group, tokens in groups.items()}


def _infer_paper_cluster(name: str, counts: dict[str, int]) -> str:
    lower = name.lower()
    if "gcbf" in lower or counts["safety_constraints"] >= 35 and counts["graph_role_executor"] >= 15:
        return "safety_graph_cbf"
    if "swarm-gen" in lower or "qed" in lower or ("swarm" in lower and counts["qd_archive"] >= 15):
        return "qd_swarm_generation"
    if "uncertain" in lower or counts["uncertainty_dynamic"] >= 20:
        return "uncertain_dynamic_qd"
    if "constrained" in lower or counts["safety_constraints"] >= 25:
        return "constrained_qd_or_safe_marl"
    if counts["qd_archive"] >= 20:
        return "qd_algorithm_baseline"
    if counts["graph_role_executor"] >= 15:
        return "graph_marl_executor"
    if counts["mpe_isaaclab"] >= 8:
        return "platform_or_drone_benchmark"
    return "background"


def _paper_hint(cluster: str) -> str:
    hints = {
        "safety_graph_cbf": "Use as the main safety-shield reference; adapt the idea as a pre-rollout proposal filter and later action-level CBF/graph-CBF layer.",
        "qd_swarm_generation": "Use as closest swarm-QD/generative swarm reference; contrast with our free-layout gene plus IsaacLab 3D validation.",
        "uncertain_dynamic_qd": "Use for noisy descriptor / dynamic environment framing; safety can be reported as uncertainty/feasibility management, not only a hard filter.",
        "constrained_qd_or_safe_marl": "Use to justify constrained MAP-Elites and safety-aware archive accounting.",
        "qd_algorithm_baseline": "Use for MAP-Elites/PGA-ME/DCRL/DNS/AutoQD baselines and ablations.",
        "graph_marl_executor": "Use for Patch280 role/GNN/attention decentralized executor.",
        "platform_or_drone_benchmark": "Use for IsaacLab/OmniDrones/Aerial Gym validation protocol, not as the novelty.",
    }
    return hints.get(cluster, "Use as background only unless it directly informs Patch279-281.")


def audit_papers() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    text_dir = OUT_DIR / "extracted_text"
    text_dir.mkdir(parents=True, exist_ok=True)
    pdfs: list[Path] = []
    for directory in PDF_DIRS:
        if directory.exists():
            pdfs.extend(sorted(directory.glob("*.pdf"), key=lambda p: p.name.lower()))
    by_hash: dict[str, list[Path]] = defaultdict(list)
    for path in pdfs:
        try:
            by_hash[_sha256(path)].append(path)
        except OSError:
            continue
    rows: list[dict[str, Any]] = []
    for idx, (digest, paths) in enumerate(sorted(by_hash.items(), key=lambda item: item[1][0].name.lower()), start=1):
        canonical = paths[0]
        text, pages, errors = _extract_pdf_text(canonical)
        clean = _clean_text(text)
        counts = _count_groups(clean, KEYWORD_GROUPS)
        cluster = _infer_paper_cluster(canonical.name, counts)
        out_name = f"{idx:03d}_{_slug(canonical.name)}.txt"
        out_path = text_dir / out_name
        header = [
            f"canonical_file: {canonical}",
            f"sha256: {digest}",
            f"duplicate_count: {len(paths)}",
            "duplicates:",
            *[f"  - {path}" for path in paths],
            "",
            "FULL_TEXT:",
            "",
        ]
        out_path.write_text("\n".join(header) + text, encoding="utf-8", errors="replace")
        rows.append(
            {
                "id": idx,
                "canonical_name": canonical.name,
                "canonical_path": str(canonical),
                "sha256": digest,
                "duplicate_count": len(paths),
                "duplicates": [str(path) for path in paths],
                "pages": pages,
                "text_chars": len(clean),
                "first_lines": _first_lines(text),
                "keyword_counts": counts,
                "cluster": cluster,
                "project_hint": _paper_hint(cluster),
                "extracted_text": str(out_path.relative_to(ROOT)),
                "extraction_errors": errors,
                "low_text_warning": len(clean) < max(500, pages * 120),
            }
        )
    summary = {
        "pdf_files": len(pdfs),
        "unique_pdfs": len(rows),
        "duplicate_groups": sum(1 for paths in by_hash.values() if len(paths) > 1),
        "cluster_counts": dict(Counter(row["cluster"] for row in rows)),
        "low_text_count": sum(1 for row in rows if row["low_text_warning"]),
    }
    return rows, summary


def _is_interesting_file(path: Path, repo_root: Path) -> bool:
    rel = path.relative_to(repo_root).as_posix().lower()
    if any(skip in rel for skip in ["__pycache__", ".git/", "baseline_images", "media/", "videos/", "results/", "docs/img"]):
        return False
    if path.name.lower().startswith("readme") or path.suffix.lower() in {".md", ".rst", ".yaml", ".yml", ".toml", ".json"}:
        return True
    if path.suffix.lower() != ".py":
        return False
    return any(token in rel for token in [
        "algo",
        "algorithm",
        "archive",
        "container",
        "emitter",
        "map",
        "qd",
        "cbf",
        "barrier",
        "safe",
        "safety",
        "env",
        "mpe",
        "gnn",
        "graph",
        "policy",
        "critic",
        "runner",
        "trainer",
        "buffer",
        "main",
        "config",
        "sampling",
    ])


def _read_sample(path: Path, limit: int = 10000) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[:limit]
    except Exception:
        return ""


def _repo_file_role(rel: str) -> str:
    lower = rel.lower()
    if "readme" in lower or lower.endswith(".md") or lower.endswith(".rst"):
        return "documentation"
    if any(token in lower for token in ["cbf", "barrier", "safe", "safety", "constraint"]):
        return "safety_layer"
    if any(token in lower for token in ["archive", "container", "mapelites", "map_elites", "repertoire"]):
        return "archive"
    if "emitter" in lower or "sampling" in lower or "mutation" in lower:
        return "emitter"
    if any(token in lower for token in ["gnn", "graph", "attention", "message"]):
        return "graph_executor"
    if any(token in lower for token in ["mpe", "env", "crazyflie", "drone"]):
        return "environment"
    if any(token in lower for token in ["actor", "critic", "policy", "ppo", "sac", "td3"]):
        return "rl_policy"
    if "trainer" in lower or "runner" in lower:
        return "training_loop"
    return "support"


def audit_repos() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    all_file_rows: list[dict[str, Any]] = []
    for repo_base in REPO_DIRS:
        if not repo_base.exists():
            continue
        for repo in sorted([p for p in repo_base.iterdir() if p.is_dir()], key=lambda p: p.name.lower()):
            files = [p for p in repo.rglob("*") if p.is_file()]
            interesting = [p for p in files if _is_interesting_file(p, repo)]
            file_counts = Counter(p.suffix.lower() or "<none>" for p in files)
            keyword_totals = Counter()
            file_roles = Counter()
            key_files: list[dict[str, Any]] = []
            for path in interesting:
                rel = path.relative_to(repo).as_posix()
                sample = _read_sample(path)
                counts = _count_groups(sample, REPO_KEYWORDS)
                keyword_totals.update(counts)
                role = _repo_file_role(rel)
                file_roles.update([role])
                score = sum(counts.values()) + (20 if role in {"safety_layer", "archive", "emitter", "graph_executor", "environment"} else 0)
                row = {
                    "repo": repo.name,
                    "relative_path": rel,
                    "bytes": path.stat().st_size,
                    "role": role,
                    "keyword_counts": counts,
                    "score": score,
                }
                all_file_rows.append(row)
                if score > 0 or role == "documentation":
                    key_files.append(row)
            key_files = sorted(key_files, key=lambda item: (item["score"], item["bytes"]), reverse=True)[:24]
            rows.append(
                {
                    "repo": repo.name,
                    "path": str(repo),
                    "file_count": len(files),
                    "python_count": int(file_counts.get(".py", 0)),
                    "markdown_count": sum(1 for p in files if p.name.lower().startswith("readme") or p.suffix.lower() in {".md", ".rst"}),
                    "size_mb": round(sum(p.stat().st_size for p in files) / (1024 * 1024), 3),
                    "file_role_counts": dict(file_roles),
                    "keyword_totals": dict(keyword_totals),
                    "key_files": key_files,
                    "project_hint": _repo_hint(repo.name, keyword_totals, file_roles),
                }
            )
    summary = {
        "repo_count": len(rows),
        "total_files": sum(row["file_count"] for row in rows),
        "total_python": sum(row["python_count"] for row in rows),
        "role_counts": dict(sum((Counter(row["file_role_counts"]) for row in rows), Counter())),
    }
    (OUT_DIR / "repo_file_index.json").write_text(json.dumps(all_file_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows, summary


def _repo_hint(name: str, keywords: Counter[str], roles: Counter[str]) -> str:
    lower = name.lower()
    if "gcbf" in lower:
        return "Directly relevant safety shield reference: use graph CBF concepts for proposal/action filtering, but do not copy wholesale into QD method."
    if "gs-marl" in lower:
        return "Relevant for MPE-first graph safe MARL gate and Patch280 role/GNN executor baseline."
    if "ma-qdax" in lower:
        return "Relevant multi-agent QDax baseline; inspect for multi-agent environment plumbing and QD emitters."
    if "qdax" == lower:
        return "Primary QD algorithm implementation reference for MAP-Elites/PGA-ME/DCRL/CMA-ME baselines."
    if "pyribs" in lower:
        return "Primary Python QD baseline implementation; useful for fast MAP-Elites/CMA-ME emitter prototypes."
    if "dcrl" in lower:
        return "Important baseline and negative warning: descriptor-conditioned actor should be compared, not revived as B1."
    if "uncertain" in lower:
        return "Use for descriptor/fitness uncertainty accounting and repeated-evaluation policy."
    if "dynamic" in lower:
        return "Use for non-stationary environment/archive refresh ideas; secondary to MPE/IsaacLab."
    if "game" in lower:
        return "Adversarial MAP-Elites idea is a distant baseline; not central to UAV free-layout safety."
    return "Background or optional baseline."


def write_markdown(papers: list[dict[str, Any]], paper_summary: dict[str, Any], repos: list[dict[str, Any]], repo_summary: dict[str, Any]) -> Path:
    md_path = OUT_DIR / "patch279_external_package_audit.md"
    lines = [
        "# Patch279 external QD-safety package audit",
        "",
        f"Date: {datetime.now().date().isoformat()}",
        "",
        "## Scope",
        "",
        "Sources:",
        "",
    ]
    for root in PACKAGE_ROOTS:
        lines.append(f"- `{root}`")
    lines.extend(
        [
            "",
            "Purpose: audit external papers and repositories for the SWEVO main line: QD x safety trade-off, free-layout gene evolution with safety constraints, and per-agent spatial distribution as an evolutionary gene.",
            "",
            "## Paper Corpus",
            "",
            "```text",
            f"pdf_files = {paper_summary['pdf_files']}",
            f"unique_pdfs = {paper_summary['unique_pdfs']}",
            f"duplicate_groups = {paper_summary['duplicate_groups']}",
            f"low_text_count = {paper_summary['low_text_count']}",
            "cluster_counts = " + json.dumps(paper_summary["cluster_counts"], ensure_ascii=False),
            "```",
            "",
            "## Repository Corpus",
            "",
            "```text",
            f"repo_count = {repo_summary['repo_count']}",
            f"total_files = {repo_summary['total_files']}",
            f"total_python = {repo_summary['total_python']}",
            "role_counts = " + json.dumps(repo_summary["role_counts"], ensure_ascii=False),
            "```",
            "",
            "## Repository Mechanism Index",
            "",
        ]
    )
    for repo in repos:
        lines.extend(
            [
                f"### {repo['repo']}",
                "",
                f"- Files: {repo['file_count']} total, {repo['python_count']} Python, {repo['markdown_count']} markdown/docs; size {repo['size_mb']} MB",
                f"- Mechanism hint: {repo['project_hint']}",
                f"- File role counts: `{json.dumps(repo['file_role_counts'], ensure_ascii=False)}`",
                "",
                "Key files:",
                "",
            ]
        )
        for item in repo["key_files"][:14]:
            lines.append(f"- `{item['relative_path']}` | role={item['role']} | score={item['score']}")
        lines.append("")
    lines.extend(["## Paper Mechanism Index", ""])
    for row in papers:
        first = row.get("first_lines", [])
        title = first[0] if first else row["canonical_name"]
        lines.extend(
            [
                f"### P{row['id']:03d}. {row['canonical_name']}",
                "",
                f"- Cluster: {row['cluster']}",
                f"- Pages/text: {row['pages']} pages, {row['text_chars']} chars",
                f"- Project hint: {row['project_hint']}",
                f"- Extracted text: `{row['extracted_text']}`",
                f"- First line/title guess: {title}",
                "",
            ]
        )
    lines.extend(
        [
            "## Audit Conclusion",
            "",
            "The external package supports the architecture reset already started in Patch275-276:",
            "",
            "```text",
            "free-layout per-agent spatial gene",
            "+ safety-aware proposal/filter",
            "+ graph/attention role-conditioned executor",
            "+ realized 3D geometry/topology archive",
            "+ MPE first, IsaacLab second, VMAS third-formal benchmark",
            "```",
            "",
            "The package does not support returning to fixed formation catalogs, descriptor-conditioned B1, or using coverage/success rate as formal archive diversity axes.",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    papers, paper_summary = audit_papers()
    repos, repo_summary = audit_repos()
    summary = {
        "schema": "md_qd_swarm_patch279_external_package_audit_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "package_roots": [str(path) for path in PACKAGE_ROOTS],
        "paper_summary": paper_summary,
        "repo_summary": repo_summary,
        "papers": papers,
        "repos": repos,
    }
    (OUT_DIR / "patch279_external_package_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_path = write_markdown(papers, paper_summary, repos, repo_summary)
    print(
        json.dumps(
            {
                "paper_summary": paper_summary,
                "repo_summary": repo_summary,
                "md": str(md_path.relative_to(ROOT)),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
