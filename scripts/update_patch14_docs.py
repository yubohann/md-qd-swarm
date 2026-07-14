"""Regenerate the MD-QD-Swarm plan HTML from the clean UTF-8 Markdown.

The script name is retained for compatibility with older audit scripts. The
current behavior intentionally avoids hard-coded plan text: the Markdown file in
the notes directory is the source of truth, and this script only renders it to a
standalone HTML page.
"""

from __future__ import annotations

import html
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT.parent / "gt_hsfp_stage1" / "notes"
PLAN_BASENAME = "MD-QD-Swarm\u4ece\u96f6\u5230\u5b8c\u6210\u5b9e\u65bd\u8ba1\u5212_2026-06-18"
MD_PATH = NOTES / f"{PLAN_BASENAME}.md"
HTML_PATH = NOTES / f"{PLAN_BASENAME}.html"


def slugify(text: str) -> str:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\- ]+", "", text).strip().lower()
    return re.sub(r"\s+", "-", cleaned) or "section"


def inline_markdown(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    return escaped.replace("  ", "<br>")


def markdown_to_html(markdown: str) -> str:
    lines = markdown.splitlines()
    out: list[str] = []
    in_code = False
    in_table = False
    in_list = False
    table_started = False

    for line in lines:
        if line.startswith("```"):
            if in_list:
                out.append("</ul>")
                in_list = False
            if in_table:
                out.append("</tbody></table>")
                in_table = False
                table_started = False
            if in_code:
                out.append("</code></pre>")
                in_code = False
            else:
                out.append("<pre><code>")
                in_code = True
            continue

        if in_code:
            out.append(html.escape(line))
            continue

        if not line.strip():
            if in_list:
                out.append("</ul>")
                in_list = False
            if in_table:
                out.append("</tbody></table>")
                in_table = False
                table_started = False
            continue

        if line.startswith("|") and line.endswith("|"):
            raw_cells = [cell.strip() for cell in line.strip("|").split("|")]
            if all(re.fullmatch(r":?-{3,}:?", cell) for cell in raw_cells):
                continue
            if not in_table:
                out.append("<table><tbody>")
                in_table = True
                table_started = False
            tag = "th" if not table_started else "td"
            cells = [inline_markdown(cell) for cell in raw_cells]
            out.append("<tr>" + "".join(f"<{tag}>{cell}</{tag}>" for cell in cells) + "</tr>")
            table_started = True
            continue

        if in_table:
            out.append("</tbody></table>")
            in_table = False
            table_started = False

        heading = re.match(r"^(#{1,4})\s+(.+)$", line)
        if heading:
            if in_list:
                out.append("</ul>")
                in_list = False
            level = len(heading.group(1))
            text = heading.group(2).strip()
            out.append(f'<h{level} id="{slugify(text)}">{html.escape(text)}</h{level}>')
            continue

        if line.startswith("- ") or re.match(r"^\d+\.\s+", line):
            if not in_list:
                out.append("<ul>")
                in_list = True
            item = re.sub(r"^\d+\.\s+|^- ", "", line).strip()
            out.append(f"<li>{inline_markdown(item)}</li>")
            continue

        if in_list:
            out.append("</ul>")
            in_list = False

        out.append("<hr>" if line.strip() == "---" else f"<p>{inline_markdown(line)}</p>")

    if in_list:
        out.append("</ul>")
    if in_table:
        out.append("</tbody></table>")
    if in_code:
        out.append("</code></pre>")
    return "\n".join(out)


def toc(markdown: str) -> str:
    items = []
    for line in markdown.splitlines():
        match = re.match(r"^(#{1,3})\s+(.+)$", line)
        if match:
            level = len(match.group(1))
            text = match.group(2).strip()
            items.append((level, text, slugify(text)))
    lines = ['<div class="toc-title">\u76ee\u5f55</div>', "<ul>"]
    for level, text, anchor in items:
        indent = f' style="margin-left:{(level - 1) * 14}px"'
        lines.append(f'<li{indent}><a href="#{anchor}">{html.escape(text)}</a></li>')
    lines.append("</ul>")
    return "\n".join(lines)


def make_html(markdown: str) -> str:
    body = markdown_to_html(markdown)
    title = "MD-QD-Swarm"
    for line in markdown.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
            break
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ --bg:#f6f7f9; --panel:#fff; --ink:#1f2937; --muted:#64748b; --line:#d9dee7; --accent:#0f766e; --code:#0f172a; }}
* {{ box-sizing:border-box; }} html {{ scroll-behavior:smooth; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",Arial,sans-serif; line-height:1.66; }}
.layout {{ display:grid; grid-template-columns:minmax(0,1fr) 320px; gap:24px; max-width:1480px; margin:0 auto; padding:28px; }}
main {{ min-width:0; background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:34px 44px; box-shadow:0 12px 32px rgba(15,23,42,.06); }}
aside {{ position:sticky; top:18px; align-self:start; max-height:calc(100vh - 36px); overflow:auto; background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:18px 20px; }}
h1,h2,h3,h4 {{ line-height:1.28; margin:1.45em 0 .65em; color:#111827; letter-spacing:0; }}
h1 {{ margin-top:0; font-size:2rem; border-bottom:3px solid var(--accent); padding-bottom:.45rem; }}
h2 {{ font-size:1.45rem; border-bottom:1px solid var(--line); padding-bottom:.35rem; }}
h3 {{ font-size:1.15rem; }}
a {{ color:#0f766e; text-decoration:none; }} a:hover {{ text-decoration:underline; }}
p {{ margin:.75rem 0; }}
ul {{ padding-left:1.35rem; }}
li {{ margin:.24rem 0; }}
pre {{ overflow:auto; background:var(--code); color:#e5e7eb; padding:14px 16px; border-radius:8px; font-size:.92rem; }}
code {{ font-family:"Cascadia Code","Consolas",monospace; }}
:not(pre)>code {{ background:#eef2f7; color:#0f172a; padding:.13rem .32rem; border-radius:4px; }}
table {{ width:100%; border-collapse:collapse; margin:1rem 0 1.25rem; font-size:.94rem; }}
th,td {{ border:1px solid var(--line); padding:8px 10px; vertical-align:top; }}
th {{ background:#f1f5f9; text-align:left; }}
hr {{ border:0; border-top:1px solid var(--line); margin:2rem 0; }}
.toc-title {{ font-weight:700; margin-bottom:.6rem; color:#111827; }}
.toc ul {{ list-style:none; padding-left:0; margin:.2rem 0; }}
.toc li {{ margin:.28rem 0; font-size:.92rem; }}
.footer {{ max-width:1480px; margin:0 auto 28px; padding:0 28px; color:var(--muted); font-size:.9rem; }}
@media (max-width:980px) {{ .layout {{ display:block; padding:14px; }} main {{ padding:24px 18px; }} aside {{ position:relative; top:auto; margin-top:18px; max-height:none; }} }}
</style>
</head>
<body>
<div class="layout">
<main>
{body}
</main>
<aside class="toc">
{toc(markdown)}
</aside>
</div>
<div class="footer">Generated from clean UTF-8 Markdown on 2026-06-20.</div>
</body>
</html>
"""


def main() -> int:
    markdown = MD_PATH.read_text(encoding="utf-8")
    HTML_PATH.write_text(make_html(markdown), encoding="utf-8", newline="\n")
    print({"md": str(MD_PATH), "html": str(HTML_PATH)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
