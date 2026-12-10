"""Template filling and a small Markdown -> self-contained HTML renderer (no extra deps)."""
from __future__ import annotations

import base64
import html
import re
from pathlib import Path

PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z0-9_]+)\s*\}\}")
IMAGE = re.compile(r"^!\[(?P<cap>[^\]]*)\]\((?P<src>[^)]+)\)$")
MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".svg": "image/svg+xml"}

CSS = """
body{font-family:Georgia,'Times New Roman',serif;max-width:46em;margin:2.5em auto;padding:0 1.2em;
line-height:1.5;color:#222;font-size:16px}
h1{font-size:1.7em;line-height:1.25;margin-bottom:.2em}h2{font-size:1.3em;margin-top:1.8em;
border-bottom:1px solid #ddd;padding-bottom:.15em}h3{font-size:1.08em;margin-top:1.4em}
figure{margin:1.4em 0;text-align:center;page-break-inside:avoid}figure img{max-width:100%}
figcaption{font-size:.86em;color:#444;text-align:left;margin-top:.4em}
table{border-collapse:collapse;margin:1em 0;font-size:.85em;width:100%;page-break-inside:avoid}
th,td{border-top:1px solid #ccc;border-bottom:1px solid #ccc;padding:.3em .45em;text-align:left;
vertical-align:top}th{background:#f4f4f4}code{font-size:.9em;background:#f4f4f4;padding:0 .2em}
.abstract{background:#fafafa;border-left:3px solid #D1495B;padding:.6em 1em}
.missing{color:#a00;font-style:italic}
@media print{body{max-width:none;margin:0;font-size:11pt}h2{page-break-after:avoid}a{color:#222}}
"""


def fill_template(text: str, values: dict[str, str], name: str = "template") -> str:
    """Replace ``{{key}}``; raise listing every unknown key (no silent blanks)."""
    missing = sorted({m.group(1) for m in PLACEHOLDER.finditer(text)} - set(values))
    if missing:
        raise KeyError(f"{name}: no value for placeholders {missing}")
    return PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), text)


def placeholders(text: str) -> list[str]:
    return sorted({m.group(1) for m in PLACEHOLDER.finditer(text)})


def _inline(text: str) -> str:
    s = html.escape(text, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![*\w])\*([^*\n]+)\*(?![*\w])", r"<em>\1</em>", s)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2">\1</a>', s)
    return s


def _table(lines: list[str]) -> str:
    def cells(line: str) -> list[str]:
        return [c.strip() for c in line.strip().strip("|").split("|")]
    head = "".join(f"<th>{_inline(c)}</th>" for c in cells(lines[0]))
    body = "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in cells(ln)) + "</tr>"
                   for ln in lines[2:])
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _figure(cap: str, src: str, base: Path) -> str:
    path = (base / src) if not Path(src).is_absolute() else Path(src)
    if not path.exists():
        return f'<p class="missing">[figure not generated: {html.escape(src)}]</p>'
    mime = MIME.get(path.suffix.lower(), "application/octet-stream")
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return (f'<figure><img src="data:{mime};base64,{data}" alt="{html.escape(cap)}">'
            f"<figcaption>{_inline(cap)}</figcaption></figure>")


def markdown_to_html(md: str, base: Path) -> str:
    """Convert the restricted Markdown produced by make_paper (headings, lists, tables, figures)."""
    out: list[str] = []
    blocks = re.split(r"\n\s*\n", md.strip())
    for block in blocks:
        lines = block.strip("\n").splitlines()
        first = lines[0].strip()
        if first.startswith("<div") or first.startswith("</div"):
            out.append(block)
        elif m := re.match(r"^(#{1,4})\s+(.*)$", first):
            lvl = len(m.group(1))
            out.append(f"<h{lvl}>{_inline(m.group(2))}</h{lvl}>")
            if len(lines) > 1:
                out.append(f"<p>{_inline(' '.join(lines[1:]))}</p>")
        elif (m := IMAGE.match(first)) and len(lines) == 1:
            out.append(_figure(m.group("cap"), m.group("src"), base))
        elif first.startswith("|") and len(lines) >= 2 and set(lines[1].replace("|", "").strip()) <= set("-: "):
            out.append(_table(lines))
        elif all(re.match(r"^\s*(- |\d+\. )", ln) or ln.startswith("  ") for ln in lines):
            tag = "ol" if re.match(r"^\s*\d+\. ", first) else "ul"
            items, cur = [], ""
            for ln in lines:
                if re.match(r"^\s*(- |\d+\. )", ln):
                    if cur:
                        items.append(cur)
                    cur = re.sub(r"^\s*(- |\d+\. )", "", ln)
                else:
                    cur += " " + ln.strip()
            items.append(cur)
            out.append(f"<{tag}>" + "".join(f"<li>{_inline(i)}</li>" for i in items) + f"</{tag}>")
        else:
            out.append(f"<p>{_inline(' '.join(ln.strip() for ln in lines))}</p>")
    return "\n".join(out)


def html_document(title: str, body: str) -> str:
    return (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>\n{body}\n</body></html>\n")
