"""Publish one dated follow-up using the report's original typography and figures."""

from html import escape
from pathlib import Path
from string import Template

from treatment.evidence_update import chart as study

HERE = Path(__file__).resolve().parent
FOLDER = HERE / "treatment/evidence_update"
DOCS = HERE.parent / "docs"


def read_article():
    """Use the same findings and figure on the website and in the repository."""
    title, lede, figure, detail, body = (
        (FOLDER / "README.md").read_text().strip().split("\n\n", 4)
    )
    asset = f"{study.SLUG}.svg"
    if not title.startswith("# ") or not body.startswith("## "):
        raise ValueError(
            "Expected a heading, summary, figure, limitation and study sections"
        )
    if not figure.startswith("![") or not figure.endswith(f"](../../../docs/{asset})"):
        raise ValueError(f"Missing study chart {asset}")
    return title[2:], lede, figure.replace("](../../../docs/", "](docs/"), detail, body


def feature(render, chart_html):
    title, lede, figure, _, _ = read_article()
    return f"""
<section class="wrap priority study-update" id="{study.SLUG}">
  <div>
    <p class="eyebrow">{escape(study.TOPIC)} · {escape(study.DATE)}</p>
    <h2>{escape(title)}</h2>
    {render(lede)}
    <p><a href="{study.SLUG}.html">{escape(study.LINK)} →</a></p>
  </div>
{chart_html(figure, study.SLUG + ".svg", study.chart())}
</section>"""


def pages(render, chart_html, name, repo, nav):
    title, lede, figure, detail, body = read_article()
    chart = study.chart()
    asset = f"{study.SLUG}.svg"
    template = Template((HERE / "evidence_page.html").read_text())
    page = template.substitute(
        title=escape(title),
        description=escape(lede.replace("**", "")),
        name=escape(name),
        repo=repo,
        nav=nav,
        topic=escape(study.TOPIC),
        date=escape(study.DATE),
        lede=render(lede),
        summary=render(detail),
        figure=chart_html(figure, asset, chart),
        body=render(body),
        slug=study.SLUG,
    )
    return {DOCS / asset: chart.svg(), DOCS / f"{study.SLUG}.html": page}
