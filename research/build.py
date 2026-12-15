"""Replay the local round and render the common DiffLab research report."""

import argparse
import hashlib
import json
import os
import subprocess
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from string import Template

import explorer
import figures
import previous_figures
import round as study
from score import read_outcomes, score

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "research"
PROJECTS = {
    "alz-perturb-gan": "Alzheimer’s",
    "osteoporosis-perturb-gan": "Osteoporosis",
    "copd-perturb-gan": "COPD",
}
URL = "https://github.com/difflabai/" + study.PROJECT
START = "<!-- begin scored round -->"
END = "<!-- end scored round -->"


def render(markdown):
    result = subprocess.run(
        [
            "pandoc",
            "--from=gfm",
            "--to=html5",
            "--wrap=none",
            "--section-divs",
            "--lua-filter",
            str(HERE / "links.lua"),
        ],
        input=markdown,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "DIFFLAB_REPO_URL": URL},
    )
    return result.stdout


class Anchors(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        anchor = dict(attrs).get("id")
        if anchor:
            self.ids.add(anchor)


def legacy_bookmarks():
    if not study.LEGACY_REPORT:
        return ""
    parser = Anchors()
    parser.feed((ROOT / "docs" / study.LEGACY_REPORT).read_text())
    anchors = json.dumps(sorted(parser.ids))
    target = json.dumps(study.LEGACY_REPORT)
    return (
        f"<script>function followStudyBookmark() {{ if ({anchors}.includes(location.hash.slice(1))) "
        f"location.replace({target} + location.search + location.hash); }} "
        "addEventListener('hashchange', followStudyBookmark); followStudyBookmark();</script>"
    )


def score_table(rows):
    table = [
        "| Ranking method | Passed / picks | Unresolved |",
        "| --- | ---: | ---: |",
    ]
    table.extend(
        f"| {r['method']} | {r['hits']} / {r['budget']} | {r['unresolved']} |"
        for r in rows
    )
    return "\n".join(table)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def followups():
    """A registered list remains visible while its outcome file is pending."""
    rounds = []
    blocks = []
    for path in sorted((HERE / "rounds").glob("*/round.json")):
        folder = path.parent
        info = json.loads(path.read_text())
        picks_file = folder / "picks.json"
        outcomes_file = folder / "outcomes.csv"
        picks = json.loads(picks_file.read_text())
        pending = not outcomes_file.exists()
        outcomes = (
            {key: None for ids in picks.values() for key in ids}
            if pending
            else read_outcomes(outcomes_file)
        )
        rows = score(picks, outcomes)
        files = [path, picks_file, ROOT / info["source"]]
        if not pending:
            files.append(outcomes_file)
        status = "Awaiting outcomes" if pending else "Scored"
        rounds.append(
            dict(
                id=folder.name,
                status=status,
                **info,
                results=rows,
                sha256={str(p.relative_to(ROOT)): digest(p) for p in files},
            )
        )
        body = status + "." if pending else score_table(rows)
        blocks.append(
            f"### {info['title']}\n\n{info['endpoint']} {info['design']} "
            f"[Source]({info['source']}) · [Registered lists]({picks_file.relative_to(ROOT)})"
            f"\n\n{body}"
        )
    return rounds, blocks


def feature(name, body, path, chart, lead):
    """Use the same caption, interpretation and sources in Markdown and HTML."""
    blocks = body.split("\n\n")
    if len(blocks) != 6:
        raise ValueError(f"Expected six blocks in {name}. See research/PROTOCOL.md")
    headline, opening, figure, context, question, links = blocks
    if (
        not headline.startswith("### ")
        or not figure.startswith("![")
        or not figure.endswith(f"](docs/{path})")
    ):
        raise ValueError(f"Expected a headline and docs/{path} in {name}")
    alt = figure[2 : figure.rindex("](")]
    if not alt.strip() or not chart.rows:
        raise ValueError(f"Missing chart readings or alternative text in {name}")
    tag = "h1" if lead else "h2"
    anchor = name.lower().replace(" ", "-")
    label = "Can an existing drug help?" if lead else name
    return f"""
<section class="feature{" lead" if lead else ""}" id="{anchor}">
  <div class="wrap comparison">
    <div class="finding">
      <p class="eyebrow">{escape(study.NAME)} <span>/</span> {label}</p>
      <{tag}>{escape(headline[4:])}</{tag}>
      {render(opening)}
    </div>
    <figure>
      <a class="enlarge" href="{path}" aria-label="Open full-size chart. {escape(alt)}">
        <img src="{path}" width="540" height="{chart.height}" alt="{escape(alt)}">
      </a>
      <figcaption>
        <details><summary>View as a table</summary>{chart.table()}</details>
        <a href="{URL}/blob/main/research/treatment/{chart.source}">Source data</a>
      </figcaption>
    </figure>
    <div class="context">
      {render(context)}
      <div class="question">{render(question)}</div>
      <div class="sources">{render(links)}</div>
    </div>
  </div>
</section>"""


def report(md, charts, medicines):
    title, *parts = md.strip().split("\n## ")
    sections = [part.split("\n", 1) for part in parts]
    names = [name for name, _ in sections]
    history = {
        "Earlier results": "Earlier cell studies and clinical comparisons",
        "Research approach": "How we chose what to test",
        "Candidate leaderboard": f"Earlier candidate rankings · {study.COUNT} {study.COUNT_LABEL}",
        "Benchmark leaderboard": "All model comparisons",
        "Evidence and reproduction": "Sources and reproduction",
    }
    if (
        not title.startswith("# ")
        or names[:2] != list(charts)
        or names[2:] != ["What did the models add?", "Next experiment", *history]
    ):
        raise ValueError("Use the common report title and section order")
    programs = []
    for slug, name in PROJECTS.items():
        current = ' aria-current="page"' if slug == study.PROJECT else ""
        url = "./" if current else f"https://difflabai.github.io/{slug}/"
        programs.append(f'<a href="{url}"{current}>{name}</a>')
    panels = [
        feature(name, body.strip(), *charts[name], lead=(index == 0))
        for index, (name, body) in enumerate(sections[:2])
    ]
    archive = []
    for name, body in sections[4:]:
        anchor = name.lower().replace(" ", "-")
        archive.append(
            f'<details id="{anchor}"><summary>{escape(history[name])}</summary>'
            f'<div class="record">{render(body.strip())}</div></details>'
        )
    return Template((HERE / "page.html").read_text()).substitute(
        title=escape(title.strip()[2:]),
        repo=URL,
        nav="".join(programs),
        nav_sections="".join(
            f'<a href="#{s.lower().replace(" ", "-")}">{s}</a>' for s in names[:2]
        ),
        snapshot=study.AS_OF,
        medicines=explorer.panel(medicines, URL),
        panels="".join(panels),
        models=render(sections[2][1].strip()),
        decisions=render(sections[3][1].strip()),
        archive="\n".join(archive),
        legacy=legacy_bookmarks(),
    )


def build():
    picks, outcomes = study.evaluate(ROOT)
    rows = score(picks, outcomes)
    receipt = {
        "project": study.PROJECT,
        "pool": study.POOL,
        "eligible": len(outcomes),
        "endpoint": study.ENDPOINT,
        "evaluation": study.EVALUATION,
        "source": study.SOURCE,
        "source_sha256": digest(ROOT / study.SOURCE),
        "results": rows,
    }
    additional, blocks = followups()
    receipt["followups"] = additional
    table = score_table(rows)
    md_path = ROOT / "RESEARCH.md"
    before, tail = md_path.read_text().split(START)
    _, after = tail.split(END)
    md = before + START + "\n\n" + table + "\n\n" + END + after
    begin, tail = md.split("<!-- begin follow-ups -->")
    _, end = tail.split("<!-- end follow-ups -->")
    md = (
        begin
        + "<!-- begin follow-ups -->\n\n"
        + "\n\n".join(blocks)
        + "\n\n<!-- end follow-ups -->"
        + end
    )
    charts = {
        "Drug search": ("search.svg", figures.candidates()),
        "Model test": ("methods.svg", figures.methods()),
    }
    medicines = explorer.listed()
    html = report(md, charts, medicines)
    return {
        **{ROOT / "docs" / path: chart.svg() for path, chart in charts.values()},
        ROOT / "docs/people.svg": previous_figures.people().svg(),
        ROOT / "docs/candidates.svg": previous_figures.candidates().svg(),
        md_path: md,
        ROOT / "docs/leaderboard.json": json.dumps(
            receipt, indent=2, ensure_ascii=False
        )
        + "\n",
        ROOT / "docs/index.html": html,
        ROOT / "docs/medicines.csv": explorer.export(medicines),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path, data in build().items():
        if args.check:
            if not path.exists() or path.read_text() != data:
                raise SystemExit(f"Stale output: {path.relative_to(ROOT)}")
        else:
            path.write_text(data)
    print(
        "Verified" if args.check else "Built",
        study.NAME,
        "research report and shortlist results",
    )
