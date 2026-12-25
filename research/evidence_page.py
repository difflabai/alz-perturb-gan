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


def overview(md, render, project):
    """Use the project goal and search method from the READMEs to open the report."""
    question, method, result, numbers, context, plan = md.split("\n\n")
    if not (
        question.startswith("# ")
        and method.strip()
        and result.startswith("**")
        and numbers.startswith("| ")
        and plan.startswith("**What’s next?** ")
    ):
        raise ValueError(
            "Expected a goal, method, finding, table, context and next test"
        )
    url = f"https://difflabai.github.io/{project}/simulation.html"
    if url + "#" not in result or url + "#" not in context:
        raise ValueError("Point readers to the method and limitations in the study")

    def local(text):
        return render(text.replace(url, "docs/simulation.html")).strip()

    introduction = Template((HERE / "overview.html").read_text()).substitute(
        question=escape(question[2:]),
        method=escape(method),
        slug="simulation",
        finding=local(result),
        numbers=render(numbers).strip(),
        context=local(context),
        next_step=local(plan),
    )
    return question[2:], method, introduction


def readmes(report):
    """Refresh only the public summary, keeping each file's local links intact."""
    start = report.split("\n## Drug search\n", 1)[0].strip()
    marker = "<!-- end overview -->"
    outputs = {}
    for path in (HERE.parent / "README.md", HERE / "treatment/README.md"):
        _, rest = path.read_text().split(marker)
        outputs[path] = f"{start}\n\n{marker}{rest}"
    return outputs


def feature(render, chart_html):
    """Keep the full plot, table and evidence links together below the short answer."""
    title, lede, figure, _, _ = read_article()
    return f"""
<details class="wrap more-results study-update" id="study-data">
  <summary id="{study.SLUG}">Earlier study · {escape(study.LINK)}</summary>
  <div class="priority">
    <div>
      <p class="eyebrow">{escape(study.TOPIC)} · {escape(study.DATE)}</p>
      <h2>{escape(title)}</h2>
      {render(lede)}
      <p><a href="{study.SLUG}.html">Full study and sources →</a></p>
    </div>
{chart_html(figure, study.SLUG + ".svg", study.chart())}
  </div>
</details>"""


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
