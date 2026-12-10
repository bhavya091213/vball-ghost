"""Build paper/paper.md, a self-contained paper/paper.html and paper/notes_for_author.md.

All numbers are read from the result files at build time. Wording of method/background
text lives in paper/templates/*.md ({{key}} placeholders); value-dependent prose lives in
vbghost.viz.paper_results / paper_reading.

Usage:
  .venv\\Scripts\\python.exe scripts\\make_paper.py --results D:\\Data\\vball-ghost-defender\\derived\\results --out paper
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from vbghost.viz.fmt import Ledger
from vbghost.viz.paper_attack import attack_read_markdown
from vbghost.viz.paper_ball3d import ball3d_values
from vbghost.viz.paper_hindsight import hindsight_markdown
from vbghost.viz.paper_reading import reading_markdown
from vbghost.viz.paper_render import fill_template, html_document, markdown_to_html, placeholders
from vbghost.viz.paper_results import results_markdown
from vbghost.viz.paper_story import conclusion_markdown, story_values
from vbghost.viz.paper_values import all_values
from vbghost.viz.results import Results, load_results

log = logging.getLogger("make_paper")
REPO_TEMPLATES = Path(__file__).resolve().parents[1] / "paper" / "templates"
BEFORE_RESULTS = ("00_front.md", "01_introduction.md", "02_related_work.md", "03_data.md", "04_method.md")
AFTER_RESULTS = ("07_limitations.md", "08_reproducibility.md")


def figure_md(fig_dir: Path, rel: str):
    """Return a function producing a Markdown figure line, or an explicit note if missing."""
    def fig(name: str, caption: str) -> str:
        if (fig_dir / f"{name}.png").exists():
            return f"![Figure: {caption}]({rel}/{name}.png)"
        log.warning("figure missing: %s", fig_dir / f"{name}.png")
        return f"*[Figure `{name}` not generated; run make_figures.py first.]*"
    return fig


def read_templates(tdir: Path, names: tuple[str, ...]) -> dict[str, str]:
    missing = [n for n in names if not (tdir / n).exists()]
    if missing:
        raise FileNotFoundError(f"templates missing in {tdir}: {missing}")
    return {n: (tdir / n).read_text(encoding="utf-8") for n in names}


def build(res: Results, out: Path, tdir: Path) -> tuple[str, Ledger, dict[str, str]]:
    led = Ledger()
    values = {**all_values(res, led), **ball3d_values(res, led), **story_values(res, led),
              "results_dir": str(res.root)}
    temps = read_templates(tdir, BEFORE_RESULTS + AFTER_RESULTS)
    fig = figure_md(out / "figures", "figures")
    parts = [fill_template(temps[n], values, n) for n in BEFORE_RESULTS]
    parts.append(results_markdown(res, led, fig))
    parts.append(reading_markdown(res, led, fig))
    parts.append(attack_read_markdown(res, led, fig))
    parts.append(hindsight_markdown(res, led, fig))
    parts.append(fill_template(temps["07_limitations.md"], values, "07_limitations.md"))
    parts.append(conclusion_markdown(values))
    parts.append(fill_template(temps["08_reproducibility.md"], values, "08_reproducibility.md"))
    used = {n: ", ".join(f"`{p}` = {values[p]}" for p in placeholders(t)) for n, t in temps.items()}
    return "\n\n".join(p.strip() for p in parts) + "\n", led, used


def notes_markdown(led: Ledger, used: dict[str, str], res: Results) -> str:
    lines = [
        "# Notes for the author: where prose depends on numbers",
        "",
        f"Generated from `{res.root}`. Regenerate with `scripts\\make_paper.py`; do not edit numbers "
        "in paper.md by hand.",
        "",
        "## 1. Template placeholders (paper/templates/*.md)",
        "",
        "Edit wording freely in the templates; keep the `{{key}}` placeholders. Unknown keys raise an "
        "error at build time.",
        "",
    ]
    lines += [f"- **{n}**: {u or 'no placeholders'}" for n, u in used.items()]
    lines += [
        "",
        "## 2. Generated, value-conditional prose",
        "",
        "Code: `src/vbghost/viz/paper_values.py` (abstract), `paper_results.py` (section 5), "
        "`paper_reading.py` (section 6), `paper_attack.py` (section 7, from `read/metrics.json`), "
        "`paper_hindsight.py` + `hindsight.py` (section 8, from `ghosts_hindsight.parquet`), "
        "`paper_story.py` (storyline sentences in abstract/introduction and section 10), "
        "`paper_ball3d.py` (3D-ball values in 4.13 and limitations; validation constants are marked "
        "'from eval run, not regenerated'), helpers in `fmt.py` (`gain_sentence`, `compare_sentence`, "
        "`auc_sentence`, `direction_word`). General rules: an effect is described only when its 95% CI "
        "excludes 0 (odds ratios: excludes 1); otherwise the text says 'no reliable effect/gain'. "
        "AUCs are called better than chance only when the CI lower bound exceeds 0.5. Overlapping "
        "intervals are never ranked. Skipped or missing sections print 'not estimable' with the "
        "reason from the result file.",
        "",
        led.to_markdown(),
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--analysis", default=None, help="analysis dir (default <results>/analysis)")
    ap.add_argument("--out", default="paper")
    ap.add_argument("--templates", default=None, help="default <out>/templates, else repo paper/templates")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tdir = Path(args.templates) if args.templates else (
        out / "templates" if (out / "templates").is_dir() else REPO_TEMPLATES)
    res = load_results(args.results, args.analysis)
    md, led, used = build(res, out, tdir)
    (out / "paper.md").write_text(md, encoding="utf-8")
    title = md.splitlines()[0].lstrip("# ").strip()
    (out / "paper.html").write_text(html_document(title, markdown_to_html(md, out)), encoding="utf-8")
    (out / "notes_for_author.md").write_text(notes_markdown(led, used, res), encoding="utf-8")
    for name in ("paper.md", "paper.html", "notes_for_author.md"):
        log.info("wrote %s", out / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
