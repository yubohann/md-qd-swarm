"""Build a mechanism-oriented reading sheet from extracted related papers."""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
FULLTEXT_DIR = ROOT / "paper_notes" / "related_papers_fulltext_2026-06-23"
MANIFEST_PATH = FULLTEXT_DIR / "manifest.json"
OUT_MD = ROOT / "paper_notes" / "patch278_related_papers_mechanism_reading_sheet_2026-06-23.md"
OUT_JSON = ROOT / "paper_notes" / "patch278_related_papers_mechanism_reading_sheet_2026-06-23.json"


KEYWORDS = {
    "safety_collision": [
        "collision",
        "avoidance",
        "safe",
        "safety",
        "velocity obstacle",
        "barrier",
        "constraint",
        "domain knowledge",
    ],
    "swarm_graph_attention": [
        "graph",
        "attention",
        "message",
        "communication",
        "neighbor",
        "flocking",
        "formation",
        "population",
        "scalable",
    ],
    "sim_to_real_low_level": [
        "sim-to-real",
        "domain randomization",
        "dynamics",
        "quadrotor",
        "tracking",
        "adaptive",
        "model-based",
        "latency",
        "wind",
    ],
    "imitation_curriculum": [
        "imitation",
        "curriculum",
        "demonstration",
        "bootstrap",
        "expert",
        "teacher",
        "cheating",
    ],
    "marl_algorithm": [
        "multi-agent",
        "centralized",
        "decentralized",
        "critic",
        "actor",
        "value",
        "ppo",
        "sac",
        "qmix",
    ],
    "navigation_foundation": [
        "language",
        "foundation",
        "navigation",
        "vision",
        "object-goal",
        "affordance",
        "value map",
    ],
}


SECTION_PATTERNS = {
    "abstract": r"(?is)\babstract\b(.{0,3500}?)(?:\b(?:index terms|keywords|introduction|1\s+introduction)\b)",
    "introduction": r"(?is)\b(?:1\s+)?introduction\b(.{0,4500}?)(?:\b(?:related work|background|method|approach|problem formulation|preliminaries)\b)",
    "method": r"(?is)\b(?:method|approach|proposed|algorithm|framework|system overview|problem formulation)\b(.{0,5000}?)(?:\b(?:experiment|evaluation|results|implementation)\b)",
    "experiments": r"(?is)\b(?:experiment|evaluation|results)\b(.{0,4500}?)(?:\b(?:discussion|conclusion|limitations)\b)",
    "conclusion": r"(?is)\b(?:conclusion|conclusions)\b(.{0,3500})",
}


def _clean(text: str) -> str:
    text = re.sub(r"===== PAGE \d+ =====", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _excerpt(text: str, limit: int = 900) -> str:
    text = _clean(text)
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " ..."


def _section(text: str, name: str) -> str:
    pattern = SECTION_PATTERNS[name]
    match = re.search(pattern, text)
    return _excerpt(match.group(1), 1100) if match else ""


def _keyword_counts(text_lower: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for group, words in KEYWORDS.items():
        counts[group] = sum(text_lower.count(word) for word in words)
    return counts


def _topic(counts: dict[str, int], name: str) -> str:
    stem = Path(name).stem.lower()
    if any(token in stem for token in ["airsim", "flightmare", "aerial_gym", "omnidrones", "isaac_lab", "gym-pybullet", "air_learning"]):
        return "simulator_platform"
    if any(token in stem for token in ["sac", "maddpg", "qmix", "actor-attention", "commnet", "tarmac", "deep_graph_network", "ppo"]):
        return "core_marl_rl_algorithm"
    if any(token in stem for token in ["language", "palm", "voxposer", "lm-nav", "foundation", "nava3", "affordance", "code_as_policies"]):
        return "foundation_navigation_llm"
    if counts["safety_collision"] >= 8 and counts["swarm_graph_attention"] >= 4:
        return "swarm_safety_or_coordination"
    if counts["sim_to_real_low_level"] >= 10:
        return "quadrotor_low_level_sim2real"
    if counts["imitation_curriculum"] >= 5:
        return "imitation_curriculum_flight"
    if counts["swarm_graph_attention"] >= 8:
        return "swarm_graph_attention"
    return "general_drone_rl"


def _title_from_first_lines(row: dict[str, Any]) -> str:
    lines = row.get("first_lines") or []
    for line in lines[:8]:
        cleaned = re.sub(r"\s+", " ", str(line)).strip()
        if cleaned.startswith("=====") or cleaned.lower().startswith("page "):
            continue
        if len(cleaned) >= 12 and not cleaned.lower().startswith(("arxiv", "ieee", "proceedings")):
            return cleaned
    return Path(str(row.get("canonical_name", ""))).stem


def _action_hint(topic: str, counts: dict[str, int]) -> str:
    if topic == "swarm_safety_or_coordination":
        return "Use as evidence for graph/local-neighbor policies, safety shielding, and domain-knowledge collision avoidance in free-layout QD."
    if topic == "swarm_graph_attention":
        return "Use for population-invariant GNN/attention executor and graph critic; avoids fixed formation catalog."
    if topic == "quadrotor_low_level_sim2real":
        return "Use for robust low-level tracking, domain randomization, latency/disturbance randomization, and adaptive residual dynamics."
    if topic == "imitation_curriculum_flight":
        return "Use for curriculum and imitation warm-start before QD/RL asks the policy to execute broad gene distributions."
    if topic == "simulator_platform":
        return "Use for IsaacLab/Aerial-Gym/OmniDrones validation protocol and parallel simulation design."
    if topic == "core_marl_rl_algorithm":
        return "Use as baseline/architecture source: CTDE critic, attention/communication, PPO/SAC/QMIX/MADDPG comparisons."
    if topic == "foundation_navigation_llm":
        return "Keep as optional high-level task proposal/semantic map reference; not core QD result."
    return "Use only if it supplies a concrete training, safety, or sim-to-real mechanism."


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for paper in manifest["unique_papers"]:
        text_path = ROOT / paper["extracted_text"]
        text = text_path.read_text(encoding="utf-8", errors="replace")
        text_lower = text.lower()
        counts = _keyword_counts(text_lower)
        topic = _topic(counts, paper["canonical_name"])
        row = {
            "id": paper["id"],
            "canonical_name": paper["canonical_name"],
            "duplicates": paper["duplicates"],
            "pages": paper["pages"],
            "text_chars": paper["text_chars"],
            "title_guess": _title_from_first_lines(paper),
            "topic": topic,
            "keyword_counts": counts,
            "action_hint": _action_hint(topic, counts),
            "abstract_excerpt": _section(text, "abstract"),
            "method_excerpt": _section(text, "method"),
            "experiments_excerpt": _section(text, "experiments"),
            "conclusion_excerpt": _section(text, "conclusion"),
            "extracted_text": paper["extracted_text"],
        }
        rows.append(row)

    topic_counts = Counter(row["topic"] for row in rows)
    summary = {
        "schema": "md_qd_swarm_related_papers_reading_sheet_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_manifest": str(MANIFEST_PATH.relative_to(ROOT)),
        "paper_count": len(rows),
        "topic_counts": dict(sorted(topic_counts.items())),
        "rows": rows,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Patch278 related papers mechanism reading sheet",
        "",
        f"Date: {datetime.now().date().isoformat()}",
        "",
        "This is a traceable reading sheet generated from full-text extraction. It is an intermediate audit, not the final synthesis.",
        "",
        "## Corpus",
        "",
        f"- PDF files: {manifest['pdf_count']}",
        f"- Unique PDFs after hash deduplication: {manifest['unique_pdf_count']}",
        f"- Duplicate groups: {manifest['duplicate_group_count']}",
        "",
        "## Topic Counts",
        "",
    ]
    for topic, count in sorted(topic_counts.items()):
        lines.append(f"- {topic}: {count}")
    lines.extend(["", "## Per-Paper Sheet", ""])
    for row in rows:
        lines.extend(
            [
                f"### {row['id']:03d}. {row['title_guess']}",
                "",
                f"- File: `{row['canonical_name']}`",
                f"- Pages: {row['pages']}; text chars: {row['text_chars']}",
                f"- Topic: {row['topic']}",
                f"- Action hint: {row['action_hint']}",
                f"- Extracted text: `{row['extracted_text']}`",
                "",
            ]
        )
        if row["abstract_excerpt"]:
            lines.extend(["Abstract excerpt:", "", row["abstract_excerpt"], ""])
        if row["method_excerpt"]:
            lines.extend(["Method excerpt:", "", row["method_excerpt"], ""])
        if row["conclusion_excerpt"]:
            lines.extend(["Conclusion excerpt:", "", row["conclusion_excerpt"], ""])
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"paper_count": len(rows), "topic_counts": dict(topic_counts), "md": str(OUT_MD.relative_to(ROOT))}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
